================================================================================
  Synthesising Optimal Digital Controllers for MIMO Systems 
                using Generative Adversarial Networks
================================================================================


I. Research Background and Motivation
================================================================================

In traditional Multiple-Input Multiple-Output (MIMO) system controller design, engineers usually rely on precise mathematical models and system identification. They apply robust control, adaptive control, or algorithms based on optimization theory (such as LQR,  H-infinity  control, etc.) for controller synthesis. These methods have the following limitations:

  1. High dependence on modeling accuracy: Accurate mathematical models are required, yet model uncertainties are prevalent in practical engineering.
  2.   High computational complexity: As the system order and constraints increase, the difficulty of solving optimization problems rises sharply.
  3.   Difficulty in multi-objective trade-offs: Balancing multiple performance indicators (such as speed, overshoot, and energy consumption) requires manual parameter tuning .
  4.   Limited generalization capability: Controllers designed for a specific system are difficult to extend to scenarios with varying parameters .

  This project proposes a data-driven method based on Generative Adversarial Networks (GANs) .   It transforms the controller design problem into an adversarial learning process, automatically exploring the parameter space to generate high-performance controllers through the competition between a generator and a discriminator .
