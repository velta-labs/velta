"""Whole LeRobot 0.7.1 ACT policies: cameras and robot state to an action chunk."""

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import OBS_ENV_STATE
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from torch import nn

from . import _processors as lerobot_utils


class Inference(nn.Module):
    """Keep LeRobot's modules and specialize token assembly for fixed cameras.

    Call with one image per camera in checkpoint order, then the robot state and,
    if the checkpoint has one, the environment state.
    """

    def __init__(self, model, *images):
        super().__init__()
        self.model = model
        config = model.config
        self.dim = config.dim_model
        self.count = len(images) + 1 + (config.env_state_feature is not None)
        # Spatial positions depend only on each camera's feature map geometry.
        positions = [model.encoder_1d_feature_pos_embed.weight]
        for image in images:
            features = model.backbone(image)["feature_map"]
            camera = model.encoder_cam_feat_pos_embed(features)
            positions.append(camera.flatten(2).transpose(1, 2)[0])
        self.cameras = len(images)
        self.register_buffer("positions", torch.cat(positions).unsqueeze(1))
        self.register_buffer("latent", torch.zeros(1, config.latent_dim))
        self.register_buffer("queries", torch.zeros(config.chunk_size, 1, self.dim))

    def forward(self, *inputs):
        m = self.model
        xs = [inputs[i] for i in range(self.count)]
        tokens = [m.encoder_latent_input_proj(self.latent).unsqueeze(1)]
        tokens.append(m.encoder_robot_state_input_proj(xs[self.cameras]).unsqueeze(1))
        if self.count > self.cameras + 1:
            tokens.append(m.encoder_env_state_input_proj(xs[-1]).unsqueeze(1))
        for image in xs[: self.cameras]:
            features = m.encoder_img_feat_input_proj(m.backbone(image)["feature_map"])
            tokens.append(features.reshape(1, self.dim, -1).transpose(1, 2))
        tokens = torch.cat(tokens, dim=1).reshape(-1, 1, self.dim)
        memory = m.encoder(tokens, pos_embed=self.positions)
        actions = m.decoder(
            self.queries,
            memory,
            decoder_pos_embed=m.decoder_pos_embed.weight.unsqueeze(1),
            encoder_pos_embed=self.positions,
        )
        return m.action_head(actions.reshape(1, -1, self.dim))


class WholePolicy(nn.Module):
    """Map RGB frames in [0, 1] and physical states to a physical action chunk."""

    def __init__(self, inference, normalize, action):
        super().__init__()
        self.inference = inference
        self.normalize = nn.ModuleList(normalize)
        self.action = action

    def forward(self, *inputs):
        xs = [inputs[i] for i in range(len(self.normalize))]
        return self.action(self.inference(*(f(x) for f, x in zip(self.normalize, xs))))


input_keys = lerobot_utils.input_keys


def whole_policy(checkpoint):
    """Return (policy, example inputs) with frozen LeRobot processors from a checkpoint."""
    policy = load(checkpoint)
    config = policy.config
    keys = input_keys(config)
    pre = lerobot_utils.processor_step(
        checkpoint, "policy_preprocessor", "normalizer_processor"
    )
    post = lerobot_utils.processor_step(
        checkpoint, "policy_postprocessor", "unnormalizer_processor"
    )
    inputs = tuple(torch.zeros(1, *config.input_features[k].shape) for k in keys)
    model = WholePolicy(
        Inference(policy.model, *inputs[: len(config.image_features)]),
        [lerobot_utils.affine(pre, k) for k in keys],
        lerobot_utils.affine(post, "action", inverse=True),
    )
    return model.eval(), inputs


def sample(height=480, width=640, *, wrist=None, env_state=None, **options):
    """Random ACT with a top camera, an optional (H, W) wrist camera and env state."""
    features = {"observation.images.top": (height, width)}
    if wrist is not None:
        features["observation.images.wrist"] = wrist
    features = {
        k: PolicyFeature(FeatureType.VISUAL, (3, *hw)) for k, hw in features.items()
    }
    features["observation.state"] = PolicyFeature(FeatureType.STATE, (14,))
    if env_state is not None:
        features[OBS_ENV_STATE] = PolicyFeature(FeatureType.ENV, (env_state,))
    config = ACTConfig(
        device="cpu",
        pretrained_backbone_weights=None,
        input_features=features,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (14,))},
        **options,
    )
    policy = ACTPolicy(config).eval()
    return policy, sample_inputs(policy)


def load(checkpoint):
    """Load a local ACT checkpoint without fetching backbone weights."""
    config = ACTConfig.from_pretrained(checkpoint, cli_overrides=["--device=cpu"])
    config.pretrained_backbone_weights = None
    return ACTPolicy.from_pretrained(checkpoint, config=config, strict=True)


def sample_inputs(policy):
    features = policy.config.input_features
    return tuple(torch.randn(1, *features[k].shape) for k in input_keys(policy.config))


def save_sample(policy, directory):
    """Save a policy with random dataset statistics as a LeRobot checkpoint."""
    from lerobot.policies.act.processor_act import make_act_pre_post_processors

    config, generator = policy.config, torch.Generator().manual_seed(0)
    stats = {}
    for key, feature in {**config.input_features, **config.output_features}.items():
        shape = feature.shape
        if feature.type is FeatureType.VISUAL:
            shape = (shape[0], 1, 1)
        mean, std = (torch.rand(shape, generator=generator) for _ in range(2))
        stats[key] = {"mean": mean, "std": std + 0.5}
    policy.save_pretrained(directory)
    for processor in make_act_pre_post_processors(config, stats):
        processor.save_pretrained(directory)


def predict(policy, pre, post, batch):
    """LeRobot's action chunk. ACT needs no noise."""
    return post(policy.predict_action_chunk(pre(batch)))


def reference(policy, checkpoint, *inputs):
    """Run LeRobot's own preprocessor, policy and postprocessor in float32."""
    from lerobot.policies.factory import make_pre_post_processors

    pre, post = make_pre_post_processors(policy.config, checkpoint)
    return predict(policy, pre, post, dict(zip(input_keys(policy.config), inputs)))


def export_spec(checkpoint, options):
    """The common export contract (see _adapters.ExportSpec) for ACT."""
    from . import _adapters

    _adapters.reject_language("act", options)
    model, inputs = whole_policy(checkpoint.path)
    config = model.inference.model.config
    names = tuple(input_keys(config))
    reference = _adapters.Reference(
        checkpoint,
        names,
        lambda: load(checkpoint.path),
        lambda policy, pre, post, batch: predict(policy, pre, post, batch),
    )
    meta = _adapters.metadata(
        checkpoint,
        names,
        chunk_size=config.chunk_size,
        n_action_steps=config.n_action_steps,
        n_obs_steps=config.n_obs_steps,
    )
    return _adapters.ExportSpec(model, inputs, names, reference, meta)
