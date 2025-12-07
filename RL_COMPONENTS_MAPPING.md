# RL Components Mapping: SimHarness & SimFire Codebase

## Executive Summary
SimHarness is an RLlib-based reinforcement learning wrapper for the SimFire fire simulation environment. The codebase uses **PyTorch** with **RLlib** for algorithm implementation (currently supporting PPO and DQN). For QR-DQN integration, you'll primarily need to modify/extend the training configuration and algorithm selection.

---

## 1. CURRENT RL AGENT IMPLEMENTATION

### Primary Location: `simharness2/` module

#### 1.1 Environment Wrapper (Policy Input/Output Interface)
**Files:**
- `simharness2/environments/rl_harness.py` - **Base class** `RLHarness(MultiAgentEnv)`
- `simharness2/environments/reactive.py` - Concrete implementation `ReactiveHarness`
- `simharness2/environments/reactive_marl.py` - Multi-agent variant `MARLReactiveHarness`

**Key Classes:**
```
RLHarness (ABC)
  ├─ Properties:
  │  ├─ observation_space: Dict[agent_id -> Box]
  │  ├─ action_space: Dict[agent_id -> Discrete or MultiDiscrete]
  │  ├─ _obs_space_in_preferred_format: True (RLlib-compatible)
  │  ├─ _action_space_in_preferred_format: True
  │
  ├─ Abstract Methods (implemented in subclasses):
  │  ├─ reset(seed, options) -> (obs_dict, info_dict)
  │  ├─ step(action_dict) -> (obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict)
  │
  └─ Internal:
     ├─ sim: FireSimulation object
     ├─ harness_to_sim: Dict mapping interactions to BurnStatus enums
     ├─ movements & interactions: List of available actions
     ├─ attributes: Observation channels (fire_map, agent_pos, etc.)

ReactiveHarness(RLHarness)
  └─ Single-agent wrapper around SimFire simulation
     ├─ Extends RLHarness.reset() and RLHarness.step()
     ├─ Handles agent movement and mitigation placement
     └─ Supports both Discrete and MultiDiscrete action spaces
```

**Important Files:**
- `simharness2/environments/rl_harness.py` (lines 167-250): Core environment initialization
- `simharness2/environments/reactive.py` (lines 157+): ReactiveHarness agent stepping logic

---

## 2. ACTION SELECTION (Where RL Agent Makes Decisions)

### 2.1 RLlib Algorithm → Action Selection Flow

**Architecture:**
```
RLlib Algorithm (PPO/DQN)
  ├─ Calls compute_actions() on Policy
  │   └─ Uses Policy Network to select actions from observations
  │
  ├─ Returns action_dict: Dict[agent_id -> action_values]
  │
  └─ Environment receives action_dict in step()
      └─ Parses actions into movement + interaction components
```

### 2.2 Action Parsing

**File:** `simharness2/environments/reactive_marl.py` (lines 243+)

**Key Method:**
```python
def _parse_action(self, action: np.ndarray) -> Tuple[int, int]:
    """Parse the action into movement and interaction."""
    # Converts single action index to (movement_idx, interaction_idx)
    # Supports both Discrete and MultiDiscrete action spaces
```

**Action Space Definition:**
- **Discrete:** Single integer encoding all movement + interaction combinations
  - Example: actions 0-8 map to combinations like (up, fireline), (down, none), etc.
- **MultiDiscrete:** Separate integers for movement and interaction
  - Example: [movement_idx, interaction_idx]

**File:** `simharness2/environments/rl_harness.py` (lines 205-210)
```python
action_shape = self._get_action_space_shape(space_type=action_space_cls)
action_space = action_space_cls(action_shape)
self.action_space = spaces.Dict(
    {agent_id: action_space for agent_id in self._agent_ids}
)
```

---

## 3. REPLAY BUFFER

### 3.1 Built-in RLlib Replay Buffer

**Ownership:** RLlib handles replay buffer internally (NOT custom in SimHarness)

**RLlib Configuration:**
- **Algorithm:** DQN or PPO
- **Buffer Type:** Depends on algorithm
  - DQN: `PrioritizedReplayBuffer` (with Prioritized Experience Replay support)
  - PPO: Generalized Advantage Estimation (GAE) buffer

**Configuration File:** `conf/rollouts/default.yaml`
```yaml
# Controls rollout and buffer behavior
num_rollout_workers: 0  # Local rollouts
num_envs_per_worker: 1
rollout_fragment_length: auto
```

### 3.2 Training Data Flow

**File:** `main.py` (lines 135-175)

```python
def train(algo: Algorithm, cfg: DictConfig) -> None:
    for i in range(cfg.stop_conditions.training_iteration):
        result = algo.train()  # <-- RLlib calls:
                               #     1. Collect rollouts (sim.step())
                               #     2. Store in replay buffer
                               #     3. Sample batch from buffer
                               #     4. Update network weights
        
        if i % checkpoint.frequency == 0:
            algo.save(checkpoint_dir)
```

---

## 4. TRAINING LOOP

### 4.1 Main Training Entry Point

**File:** `main.py`

**Functions:**
```python
@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    # 1. Initialize Ray and algorithm
    algo = _build_algo_cfg(cfg)  # Lines 238-300
    
    # 2. Run training loop
    if cfg.cli.mode == "train":
        train(algo, cfg)  # Lines 135-175
    elif cfg.cli.mode == "tune":
        tune_run(algo, cfg)  # Lines 52-129
```

### 4.2 Algorithm Configuration

**File:** `main.py` (lines 238-300)

```python
def _build_algo_cfg(cfg: DictConfig) -> Tuple[Algorithm, AlgorithmConfig]:
    # Build algorithm config from Hydra configuration
    algo_cfg = get_trainable_cls(cfg.algo.name).get_default_config()
    
    # cfg.algo.name: "DQN", "PPO", etc. from conf/config.yaml
    
    # Chain configuration methods:
    algo_cfg = (
        algo_cfg.training(**cfg.training)         # Training hyperparams
        .environment(**env_settings)              # Env config
        .framework(**cfg.framework)               # PyTorch
        .rollouts(**cfg.rollouts)                 # Buffer & rollout config
        .evaluation(**eval_settings)              # Eval config
        .exploration(...)                         # Exploration strategy
        .resources(**cfg.resources)               # GPU/CPU allocation
        .callbacks(make_multi_callbacks(callbacks))  # Custom callbacks
    )
    
    # Multi-agent setup if needed
    if issubclass(env_cls, MultiAgentEnv):
        algo_cfg = algo_cfg.multi_agent(...)
    
    return algo_cfg
```

### 4.3 Training Iteration Details

**Main Training Loop:**
```python
def train(algo: Algorithm, cfg: DictConfig) -> None:
    for i in range(cfg.stop_conditions.training_iteration):
        LOGGER.info(f"Training iteration {i}.")
        
        # Single training iteration:
        result = algo.train()
        # Returns dict with metrics:
        # {
        #   "timesteps_total": int,
        #   "episode_reward_mean": float,
        #   "policy_loss": float,
        #   ... (algorithm-specific losses)
        # }
        
        # Checkpoint every N iterations
        if i % cfg.checkpoint.checkpoint_frequency == 0:
            algo.save(checkpoint_dir)
        
        # Stop condition
        if (result["timesteps_total"] >= cfg.stop_conditions.timesteps_total or
            result["episode_reward_mean"] >= cfg.stop_conditions.episode_reward_mean):
            break
```

### 4.4 Configuration Files

**Main Config Structure:**
```
conf/
├─ config.yaml                    # Master config
│  └─ algo.name: "DQN" or "PPO"
│  └─ stop_conditions
│
├─ training/
│  ├─ default.yaml              # General training params
│  ├─ ppo_with_custom_model.yaml # PPO-specific config
│  └─ model/
│     └─ screen_size_128.yaml   # Network architecture
│
├─ framework/
│  └─ default.yaml              # framework: torch
│
├─ rollouts/
│  └─ default.yaml              # Replay buffer config
│
├─ environment/
│  └─ default.yaml              # Environment config
│
└─ exploration/
   └─ default.yaml              # Exploration strategy
```

**Key Algorithm Selection:**
```yaml
# conf/config.yaml
algo:
  name: DQN  # or "PPO"
  checkpoint_path: null
```

---

## 5. NETWORK ARCHITECTURES

### 5.1 Custom Vision Network (DQN)

**File:** `simharness2/models/custom_dqn_torch_model.py`

**Class:** `CustomDQNTorchVisionNet(VisionNetwork)`
```python
class CustomDQNTorchVisionNet(VisionNetwork):
    """Vision network that reports metrics (ie. q_loss) during forward pass."""
    
    def metrics(self) -> Dict[str, TensorType]:
        # Returns q_loss for monitoring
        # Inherits forward() from VisionNetwork
```

**Architecture:**
- Parent: RLlib's `VisionNetwork`
- Input: Image observations (fire_map)
- Output: Q-values for each action

**Registration:**
```python
# simharness2/models/__init__.py
ModelCatalog.register_custom_model(
    "metric_reporting_vision_network", CustomDQNTorchVisionNet
)
```

### 5.2 Custom Multimodal Network (PPO/General)

**File:** `simharness2/models/custom_multimodal_torch_model.py`

**Class:** `CustomMultimodalTorchModel(TorchModelV2, torch.nn.Module)`

**Architecture:**
```python
class CustomMultimodalTorchModel(TorchModelV2, torch.nn.Module):
    """Custom model for multimodal (fire_map + agent_position) data"""
    
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        # Fire map (CNN branch):
        self._conv_model = Sequential([
            SlimConv2d(in_channels, out_channels, kernel, stride, padding, ...),
            # ... multiple conv layers from model_config['conv_filters']
            Flatten()
        ])
        
        # Combined FC (fire_map_features + agent_pos):
        self._fc_model = Sequential([
            SlimFC(in_size, hidden, activation),
            # ... multiple FC layers
            SlimFC(hidden, num_outputs)  # Output logits for policy
        ])
        
        # Value head (separate branch):
        self._fc_value = Sequential([
            SlimFC(..., hidden, ...),
            # ...
            SlimFC(hidden, 1)  # Output value estimate
        ])
    
    def forward(self, input_dict, state, seq_lens):
        # Extract observations
        orig_obs = input_dict[SampleBatch.OBS]
        fire_map = orig_obs["fire_map"]
        agent_pos = orig_obs["agent_pos"]
        
        # Process fire_map through CNN
        conv_out = self._conv_model(fire_map)
        
        # Concatenate with agent position
        self._features = torch.cat([conv_out, agent_pos], dim=-1)
        
        # Policy head
        out = self._fc_model(self._features)
        return out, state
    
    def value_function(self):
        # Value head
        return self._fc_value(self._features).squeeze(1)
```

**Configuration:**
```yaml
# conf/training/model/screen_size_128.yaml
conv_filters: [
  [16, [2, 2], 2],    # 16 channels, 2x2 kernel, stride 2
  [32, [2, 2], 2],    # 32 channels, 2x2 kernel, stride 2
  [64, [4, 4], 4],    # 64 channels, 4x4 kernel, stride 4
  [256, [8, 8], 1]    # 256 channels, 8x8 kernel, stride 1
]
fcnet_hiddens: [256, 256]  # Hidden layers for FC
fcnet_activation: relu
```

**Registration:**
```python
# simharness2/models/__init__.py
ModelCatalog.register_custom_model("multimodal_network", CustomMultimodalTorchModel)
```

### 5.3 Network Selection in Config

**File:** `conf/training/ppo_with_custom_model.yaml`

```yaml
train_batch_size: 1000

model:
  custom_model: multimodal_network  # Use custom multimodal model
  # OR: custom_model: metric_reporting_vision_network (for DQN)
  
  conv_filters: [...]  # Model-specific config
  fcnet_hiddens: [256, 256]
  fcnet_activation: relu
```

---

## 6. OBSERVATION STRUCTURE

### 6.1 Observation Space Definition

**File:** `simharness2/environments/rl_harness.py` (lines 195-210)

**Observation Format:**
```python
observation_space = spaces.Dict({
    "fire_map": spaces.Box(low, high, shape=(128, 128, num_channels), dtype=np.float32),
    # Channels include:
    # - Fire status (BurnStatus.UNBURNED, BURNING, BURNED)
    # - Mitigation status (FIRELINE, WETLINE, SCRATCHLINE)
    # - Agent position encoding
    
    "agent_pos": spaces.Box(low, high, shape=(2,), dtype=np.float32),
    # Agent's (x, y) position
})
```

### 6.2 Normalized Attributes

**File:** Configuration files (e.g., `conf/environment/default.yaml`)

```yaml
attributes:
  - fire_map
  - agent_pos
  - wind_speed
  - humidity
  # ... custom channels

normalized_attributes:
  - fire_map
  - wind_speed
  - humidity
```

---

## 7. REWARD FUNCTION

### 7.1 Reward Classes

**File:** `simharness2/rewards/`

**Base Class:** `base_reward.py`
```python
class BaseReward(ABC):
    @abstractmethod
    def get_reward(self, *, timestep, sim_run, done_episode, agents, agent_speed, **kwargs):
        """Return reward for current timestep"""
```

**Implementations:**
- `area_saved_reward.py`: `AreaSavedReward`
- `mixed_local_global_reward.py`: `MixedLocalAreaSavedReward`, `MixedForwardAreaSavedReward`

**Key Method:**
```python
def get_reward(self, *, timestep, sim_run, done_episode, agents, **kwargs) -> float:
    if sim_run:
        # Episode end reward
        return final_episode_reward
    else:
        # Intermediate timestep reward
        return self.get_timestep_intermediate_reward(timestep, **kwargs)
```

### 7.2 Reward Calculation in Environment

**File:** `simharness2/environments/reactive.py`

```python
def step(self, action_dict):
    # Process actions
    obs, truncated, terminated = self._do_step(action_dict)
    
    # Compute rewards
    rewards = {
        agent_id: self.reward_fn.get_reward(
            timestep=self.timestep,
            sim_run=sim_run,
            done_episode=terminated or truncated,
            agents=self.agents,
            ...
        )
        for agent_id in self.agent_ids
    }
    
    return obs, rewards, terminated_dict, truncated_dict, info_dict
```

---

## 8. CALLBACKS & MONITORING

### 8.1 Initialization Callback

**File:** `simharness2/callbacks/initalize_simfire.py`

**Class:** `InitializeSimfire(DefaultCallbacks)`
- Initializes SimFire environments before training
- Sets up fire initial positions
- Configures agent spawn locations

### 8.2 Rendering Callback

**File:** `simharness2/callbacks/render_env.py`

**Class:** `RenderEnv(DefaultCallbacks)`
- Renders environment during evaluation
- Creates visualizations

### 8.3 Aim Logger Callback

**File:** `simharness2/logger/aim.py`

**Class:** `AimLoggerCallback`
- Logs metrics to Aim experiment tracker
- Tracks training progress

---

## 9. INSERTION POINTS FOR QR-DQN

### 9.1 Algorithm Registration
**Where:** RLlib's `get_trainable_cls(cfg.algo.name)`
- RLlib already supports QR-DQN (as of recent versions)
- **Action:** Add `algo.name: QR-DQN` to config file

### 9.2 Custom Q-Network (if needed)
**File:** `simharness2/models/custom_qrdqn_torch_model.py` (NEW)

**Requirements:**
- Extend `TorchModelV2`
- Output shape: `(batch_size, num_actions * num_quantiles)`
- Implement quantile regression loss compatible with QR-DQN policy

### 9.3 Configuration File (NEW)
**File:** `conf/training/qrdqn_config.yaml` (NEW)

```yaml
# QR-DQN specific hyperparameters
num_atoms: 200  # Number of quantiles
v_min: -10.0    # Min value for support
v_max: 10.0     # Max value for support
```

### 9.4 Update Main Config

**File:** `conf/config.yaml`

```yaml
algo:
  name: QR-DQN  # Change from DQN to QR-DQN
```

---

## 10. KEY FILES SUMMARY TABLE

| Component | File | Class | Purpose |
|-----------|------|-------|---------|
| **Environment** | `simharness2/environments/rl_harness.py` | `RLHarness` | Base gym-compatible environment |
| **Single-Agent Env** | `simharness2/environments/reactive.py` | `ReactiveHarness` | Single agent implementation |
| **Multi-Agent Env** | `simharness2/environments/reactive_marl.py` | `MARLReactiveHarness` | Multi-agent variant |
| **DQN Model** | `simharness2/models/custom_dqn_torch_model.py` | `CustomDQNTorchVisionNet` | Vision network for DQN |
| **Multimodal Model** | `simharness2/models/custom_multimodal_torch_model.py` | `CustomMultimodalTorchModel` | Multimodal network (CNN + FC) |
| **Model Registry** | `simharness2/models/__init__.py` | - | Registers custom models |
| **Training Loop** | `main.py` | `train()`, `_build_algo_cfg()` | Main training orchestration |
| **Reward Functions** | `simharness2/rewards/` | `BaseReward` & subclasses | Reward computation |
| **Callbacks** | `simharness2/callbacks/` | Various | Training callbacks |
| **Config Root** | `conf/config.yaml` | - | Master configuration |
| **Training Config** | `conf/training/default.yaml` | - | Hyperparameters |
| **Framework Config** | `conf/framework/default.yaml` | - | PyTorch settings |
| **Rollout Config** | `conf/rollouts/default.yaml` | - | Buffer & rollout settings |

---

## 11. EXECUTION FLOW DIAGRAM

```
┌─────────────────────────────────────────────────────────────────┐
│                         main.py                                 │
│  @hydra.main(config_path="conf", config_name="config")         │
└──────────────────────────┬──────────────────────────────────────┘
                          │
                          ▼
            ┌─────────────────────────────┐
            │  _build_algo_cfg(cfg)       │
            │  Loads config from Hydra    │
            └──────────────┬──────────────┘
                          │
                ┌─────────┴─────────┐
                ▼                   ▼
      ┌──────────────────┐  ┌───────────────────┐
      │ Training Config  │  │ Environment Setup │
      │ (PPO/DQN params) │  │ (Simulation init) │
      └──────────────────┘  └───────────────────┘
                │                   │
                └─────────┬─────────┘
                          ▼
            ┌─────────────────────────────┐
            │  algo_cfg.training()        │
            │  algo_cfg.environment()     │
            │  algo_cfg.framework()       │ (RLlib chains config)
            │  algo_cfg.rollouts()        │
            │  algo_cfg.evaluation()      │
            └──────────────┬──────────────┘
                          │
                          ▼
            ┌─────────────────────────────┐
            │  Algorithm = algo_cfg.build()   │
            │  (DQN/PPO with PyTorch)     │
            └──────────────┬──────────────┘
                          │
                ┌─────────┴──────────┐
                │                    │
                ▼                    ▼
        ┌──────────────────┐  ┌─────────────────┐
        │  train()         │  │  tune_run()     │
        │  (simple loop)   │  │  (ray.tune)     │
        └────────┬─────────┘  └─────────────────┘
                │
        ┌───────┴────────┐
        │                │
        ▼                ▼
┌────────────────┐ ┌──────────────────────┐
│  algo.train()  │ │ For each iteration:  │
│ (per iteration)│ │ - collect rollouts   │
└────────────────┘ │ - sample batch       │
                   │ - update network     │
                   │ - compute metrics    │
                   └──────────────────────┘
                        │
                        ▼
            ┌──────────────────────────┐
            │ Environment.step()       │
            │ (ReactiveHarness)        │
            └───────────┬──────────────┘
                        │
        ┌───────────────┼───────────────┐
        ▼               ▼               ▼
   ┌─────────┐  ┌────────────┐  ┌──────────┐
   │ Obs     │  │ Reward     │  │ Done     │
   │ (dict)  │  │ (float)    │  │ (bool)   │
   └─────────┘  └────────────┘  └──────────┘
        │
        │ Stored in Replay Buffer (RLlib)
        │
        ▼
   ┌──────────────────┐
   │ Network Update   │
   │ (backward pass)  │
   └──────────────────┘
```

---

## 12. NEXT STEPS FOR QR-DQN INTEGRATION

1. **Check RLlib Version Support**: Verify QR-DQN is available in your RLlib version
2. **Create QR-DQN Config**: Add `conf/training/qrdqn_specific.yaml` with quantile settings
3. **Optional Custom Model**: Create `simharness2/models/custom_qrdqn_torch_model.py` if custom Q-network needed
4. **Update Algorithm Name**: Change `conf/config.yaml` `algo.name` to `QR-DQN`
5. **Test Integration**: Run training with new algorithm
6. **Tune Hyperparameters**: Adjust quantile-specific settings (num_atoms, v_min, v_max)

