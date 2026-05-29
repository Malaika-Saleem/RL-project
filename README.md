# Forest Fire Mitigation Using QR-DQN

### A Distributional Reinforcement Learning Approach for Wildfire Suppression

## Overview

This project explores the application of **Quantile Regression Deep Q-Networks (QR-DQN)** for wildfire mitigation in simulated disaster environments. Unlike traditional reinforcement learning approaches that estimate only expected rewards, QR-DQN models the **entire distribution of returns**, enabling more robust and risk-aware decision making in highly stochastic wildfire conditions.

The work builds upon the wildfire mitigation environment introduced by Tapley et al. and demonstrates how distributional reinforcement learning can improve suppression efficiency, training stability, and resilience against extreme fire propagation events.

---

## Abstract

Wildfires present severe threats to ecosystems, infrastructure, and human life, especially under increasingly unpredictable climate conditions. Traditional reinforcement learning approaches such as DQN focus on expected future rewards and often fail to capture uncertainty in highly dynamic environments.

This research introduces **QR-DQN (Quantile Regression Deep Q-Network)** into wildfire mitigation for the first time. By learning the full distribution of possible future returns rather than a single expectation, QR-DQN enables more stable and risk-sensitive suppression policies.

Experimental results show that QR-DQN outperforms baseline DQN in:

* Area preservation
* Burned-cell reduction
* Reward stability
* Convergence smoothness
* Suppression efficiency

---

# Key Contributions

* First implementation of **QR-DQN** in wildfire mitigation environments
* Integration with the **MITRE wildfire simulator**
* Distributional return estimation for fire-suppression policies
* Comparative analysis between QR-DQN and traditional DQN
* Improved robustness in stochastic wildfire scenarios

---

# Methodology

## Environment Setup

The wildfire environment is modeled as a 2D spatial grid where each cell contains:

* Fuel load
* Burn status
* Wind/environmental conditions

At every timestep, the agent selects suppression actions such as:

* Deploying water drops
* Constructing firebreaks
* Resource redistribution

Fire spread evolves probabilistically based on environmental conditions.

---

## QR-DQN Framework

QR-DQN extends Deep Q-Networks by estimating a set of quantiles that represent the **full distribution of future returns**.

Instead of predicting:

```text
Q(s, a)
```

the model predicts:

```text
Z(s, a)
```

where:

* Each action outputs multiple quantile estimates
* Distributional learning captures uncertainty and rare catastrophic events
* Quantile Huber Loss is used for optimization

The robust quantile regression loss is defined as:

\rho_{\kappa,\tau}(u)=|\tau-\mathbb{1}{u<0}|L_{\kappa}(u)

---

# System Architecture

The overall architecture contains the following modules:

## 1. State Encoder

A convolutional neural network (CNN) processes:

* Fire spread maps
* Fuel inventories
* Wind conditions

## 2. Quantile Estimator

Predicts **N quantiles** for each possible action.

## 3. Target Network

Stabilizes training using delayed distributional targets.

## 4. Replay Buffer

Stores transition tuples:

```text
(s, a, r, s')
```

for experience replay.

## 5. Action Selection

Uses an ε-greedy policy over the mean of predicted quantiles.

---

# Experimental Setup

Experiments were conducted using the MITRE wildfire simulation environment.

## Evaluation Metrics

* Percentage of grid saved
* Number of burned cells
* Suppression efficiency
* Variance in episodic returns

Baseline comparisons were performed against standard DQN.

---

# Results

QR-DQN demonstrated significant improvements over traditional DQN:

## Performance Improvements

* Higher mean rewards
* Better final rewards
* Reduced reward variance
* More stable convergence
* Improved suppression decisions

## Observations

* QR-DQN learned more conservative policies in high-risk regions
* Better anticipation of catastrophic fire spread events
* Smoother training curves compared to DQN
* Increased cumulative reward over training episodes

---

# Research Findings

The experiments indicate that distributional reinforcement learning is highly suitable for disaster-response systems where uncertainty and rare extreme events are critical.

QR-DQN proved effective in:

* Risk-sensitive policy learning
* Handling stochastic wildfire dynamics
* Improving mitigation reliability
* Reducing instability during training

---

# Limitations

Current limitations of the system include:

* Simplified wildfire simulation environment
* Lack of realistic terrain and meteorological complexity
* Higher computational overhead compared to DQN
* No real-world logistical constraints (crew movement, equipment delays, etc.)

---

# Future Work

Potential future improvements include:

* Integration with real-world wildfire datasets
* Multi-agent wildfire suppression systems
* UAV-assisted mitigation strategies
* Hybrid physical + RL wildfire simulations
* Real-time disaster response deployment
* Incorporating weather forecasting models

---

# Tech Stack

* Python
* PyTorch
* NumPy
* OpenAI Gym-style RL environments
* MITRE Wildfire Simulator
* Matplotlib

---

# Research Paper

**Title:**
*Forest Fire Mitigation Using Quantile Regression DQN (QR-DQN): A Reinforcement Learning Approach*

## Authors

* Hafsa Siddiqua
* Malaika Saleem
* Daniya Qasim

Department of Artificial Intelligence
FAST-NUCES, Islamabad, Pakistan

---

# References

This work builds upon prior research in:

* Reinforcement learning for wildfire mitigation
* Distributional reinforcement learning
* UAV wildfire monitoring
* Multi-agent disaster response systems

Key references include works by:

* Tapley et al.
* MITRE Corporation
* IEEE wildfire RL studies
* Deep RL disaster management frameworks

---

# Conclusion

This research demonstrates the effectiveness of **distributional reinforcement learning** for wildfire mitigation. By modeling return distributions instead of expected values alone, QR-DQN achieves more stable, robust, and risk-aware wildfire suppression policies.

The results highlight the strong potential of QR-DQN in future intelligent disaster-response systems and real-world wildfire management applications.

---

# License

This project is intended for academic and research purposes.

---

# Citation

If you use this work in your research, please cite the original paper.

```bibtex
@article{qr_dqn_wildfire_2026,
  title={Forest Fire Mitigation Using Quantile Regression DQN (QR-DQN): A Reinforcement Learning Approach},
  author={Siddiqua, Hafsa and Saleem, Malaika and Qasim, Daniya},
  year={2026}
}
```
