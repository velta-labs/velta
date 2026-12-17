# Why we’re building Velta

**Velta is a computer company. Our first product is software.**

We want to make it affordable to run AI on machines you own. We’re starting with robots.

## How little computer does a useful robot need?

Imagine a robot arm sorting parts into bins. One camera looks down at the workbench. Another sits on the wrist. A workstation under the bench runs the model that tells the arm what to do next.

We want to unplug the workstation and put the computer on the arm.

Switching processors can change how the software resizes an image, rounds a number or schedules the next move. Suppose the arm starts dropping parts. Where do you look first?

You should be able to take the camera frames and joint positions back to your desk and ask, *Did the two computers predict the same motion?*

With Velta, you can run [one model file](architecture.md#the-velta-file) on both machines. In `exact` mode, the [BF16/INT8 specification](arithmetic.md) requires the same model and the same input bytes to produce identical predictions, bit for bit. That gives you a reference when you switch to `fast` mode.

Then go back to the workbench. Two setups can sort the same number of parts in an hour and still drop different ones. We want to know which parts they drop, what each computer costs and how much energy it takes to fill a bin.

## What ownership means to us

If Velta disappeared tomorrow, you should still be able to run your model offline, inspect the code, fix a bug and move to another processor.

That’s why we build the [compiler and runtime](../README.md) in the open. We want you to be able to [repeat our measurements](../bench/README.md), challenge our assumptions and [show us what we missed](../CONTRIBUTING.md).

We intend to build our first computer around a processor you can buy today. It’ll have to earn its place on that arm.

**We’ll know we got it right when you choose our computer even though we made it easy to use someone else’s.**
