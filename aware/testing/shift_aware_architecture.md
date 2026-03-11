# Shift-Aware Meta-PPO Architecture

This diagram visualizes how the new Shift-Aware components integrate into the existing AWARE architecture.
You can view this diagram using any Markdown tool that supports Mermaid.js, or copy-paste the code block below into [Mermaid Live Editor](https://mermaid.live) to export it as a PNG/SVG for your research paper!

```mermaid
flowchart TD
    %% Styles
    classDef existing fill:#eeeeee,stroke:#333333,stroke-width:1px
    classDef modified fill:#fff9c4,stroke:#fbc02d,stroke-width:2px,stroke-dasharray: 5 5
    classDef new fill:#c8e6c9,stroke:#2e7d32,stroke-width:2px
    classDef k8s fill:#ffcdd2,stroke:#c62828,stroke-width:1px
    
    %% Environment Subgraph
    subgraph Env [1. RL Environment]
        K8s[Kubernetes]:::k8s
        MPA[MPA Wrapper]:::existing
        K8s -- Monitoring Data --> MPA
        MPA -- Set scaling configs --> K8s
    end

    %% Core Components
    API[RL API Gateway]:::existing
    BaseLearner[RL Agent Base-learner]:::existing
    MetaLearner[Meta-learner]:::existing
    DB[(RL Trajectory DB)]:::existing
    UserAPI[User API]:::existing

    %% Standard Connections
    Env <-->|State, Reward, Actions| API
    API <-->|Online Mode| BaseLearner
    API -->|Trajectories| DB
    DB -->|Offline Mode| BaseLearner
    DB -->|Trajectories| MetaLearner
    MetaLearner -->|Embeddings| BaseLearner

    %% Shift-Aware Subgraph
    subgraph Monitoring [3. Shift-Aware Monitoring and Retraining Module]
        Detector[RL Retraining Detector]:::existing
        ShiftDetector[Distribution Shift Detector <br> KL-Divergence]:::new
        Trigger[RL Retraining Trigger]:::modified
        
        ShiftDetector ==>|D_KL > Threshold| Trigger
        Detector -->|Rewards Drop| Trigger
    end

    %% Shift Detector Inputs
    DB -.->|1. State Features: CPU, SLO, Arrival Rate| ShiftDetector
    DB -->|Past X Rewards| Detector
    UserAPI -->|YAML Profile| Detector
    
    %% Adaptive Recovery Actions (The 3 Stages)
    Trigger ========>|2a. Meta-Buffer Reset| MetaLearner
    Trigger ========>|2b. Exploration Reactivation & Boost LR| BaseLearner
    
    %% Re-baselining Feedback Loop
    BaseLearner -.->|3. Distribution Re-baselining upon Convergence| ShiftDetector

```

### Key Highlights for your Paper:
1. **Green Box (`Distribution Shift Detector`)**: This is our completely new module. It pulls state features directly from the Trajectory DB instead of just looking at rewards.
2. **Thick Bold Arrows (`====>`)**: These represent the immediate, high-priority fallback mechanisms we implemented (Meta-Buffer Reset for the Meta-Learner, and LR Boost / Exploration Reactivation for the Base-Learner).
3. **Dotted Feedback Loop (`-.->`)**: This represents the final Stage 3 where the Base-Learner achieves reward stability and loops back to update the new KL Divergence baseline.
