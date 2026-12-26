---
title: How LLMs Work
layout: default
permalink: /research/llm_systems
published: true
---

# How LLMs Work

## TL;DR

- **Training** turns next-token prediction into useful behavior: pre-training adds knowledge, fine-tuning adds format, and preference tuning or RL optimizes for a chosen goal.
- **Systems** work is mostly about memory. FlashAttention, sharding, and KV caching all change what a GPU has to store, move, or recompute.
- **Agents** are a model plus a harness: retrieval supplies facts, tools supply actions, and the harness runs the loop.

> [!NOTE]
> These notes follow [Stanford CME295](https://cme295.stanford.edu/syllabus/) (Autumn 2026). The RL part also draws on Guo and Dou's lecture [^16]. For attention, RoPE, and model architecture, start with [How Transformer LLMs Work]({{ site.baseurl }}/research/transformer_llms). Results come from the cited papers; the only code tested here is the NumPy snippet in 3.1.

## Why It Matters

A model trained only to predict the next token continues your text; it does not try to help you. Each part of this post closes one gap:

| Gap | What closes it | Section |
| --- | --- | --- |
| Continues text instead of answering | Fine-tuning and preference tuning | [1. Training](#training) |
| Imitates examples instead of optimizing results | Reinforcement learning | [2. RL](#rl) |
| Too large and slow to train and serve cheaply | Memory-aware systems | [3. Systems](#systems) |
| Has outdated knowledge and cannot act | Retrieval, tools, and a harness | [4. Agents](#agents) |

## 1. Training: From Raw Text to a Helpful Model {#training}

> [!TIP]
> Pre-training teaches the model what text looks like. SFT shows it what a good answer looks like (e.g., an instruction-following assistant, domain specialist). Preference tuning teaches it which of two answers is better.

![LLM training pipeline: self-supervised pre-training produces a base model, supervised fine-tuning produces the SFT model, and DPO uses preference data sampled from the SFT model to produce the aligned model]({{ site.baseurl }}/assets/images/Research/llm-training-pipeline-dpo.svg)

*One common recipe. Stage order, loss masking, and the source of the preference pairs vary between models.*

### 1.1. Pre-training

The model learns to predict the next token with a cross-entropy loss, often reported as **bits-per-byte (BPB)** so that models with different tokenizers can be compared. A typical pipeline has three phases, all **self-supervised**: the labels are the next tokens in the data, so nobody has to annotate anything.

| Phase | Data | Purpose |
| --- | --- | --- |
| **Pre-training** | Broad text and code, in shorter sequences (e.g., 8K tokens for Llama 3) | Learn general patterns and knowledge |
| **Mid-training** | Smaller, curated, high-quality sets | Shift the model toward target tasks |
| **Long-context training** | Long documents | Extend the window (e.g., to 128K), often by raising RoPE's base frequency [^1] or interpolating positions [^2] |

The order and sequence lengths vary by model. Llama 3, for example, extended its context to 128K tokens first and upsampled its highest-quality data at the very end [^29].

The result is a **base model**. It has broad knowledge, but it treats your input as <mark>the start of a document, not a request</mark>.

### 1.2. Supervised fine-tuning (SFT)

SFT updates the weights on prompt–response pairs, formatted with a chat template that marks each role. The objective is still next-token prediction. In a common setup, **the loss covers only the response tokens**: the model reads the prompt as context but is not graded on it, because at inference time the user writes the prompt. The loss can also cover the full sequence [^30].

**Instruction tuning** is SFT on instructions that span many tasks, so the model learns to follow instructions in general. For chat models, the two terms are often used interchangeably.

> [!WARNING]
> - **Data-bound:** quality matters, and prompts unlike the training set may be handled poorly.
> - **Forgetting:** some general abilities can be lost (*catastrophic forgetting*).
> - **Exposure bias:** SFT trains on reference prefixes, but generation continues from the model's own tokens, so early mistakes can compound. On-policy RL trains on the model's own attempts instead [^16].
> - **Memory:** full fine-tuning stores gradients and optimizer states for every parameter, which motivates LoRA.

### 1.3. LoRA: fine-tuning with few parameters

**LoRA** [^3] freezes the pre-trained weights $W_0$ and learns only a small, low-rank *update*:

$$W = W_0 + \frac{\alpha}{r} BA, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k)$$

Here $r$ is the rank and $\alpha$ is a scaling hyperparameter. The paper's hypothesis is that adapting a pre-trained model needs a change of low "intrinsic rank", so a small $r$ captures most of it.

- **Cheap to train:** $r(d + k)$ parameters instead of $dk$. With $d = k = 4096$ and $r = 8$, that is 65,536 instead of 16,777,216, or about 0.4%.
- **Safe start:** $A$ is random and $B = 0$, so training begins exactly at the pre-trained model.
- **No inference cost:** the update can be merged into $W_0$ after training.
- **Where to apply it:** the FFN layers or all linear layers. The original paper adapted only the attention projections, which later work found weaker [^4] [^5].
- **Trade-off:** it can trail full fine-tuning when there is a lot of new knowledge to learn, but it tends to forget less [^6].

### 1.4. Preference tuning

SFT teaches by example; preference tuning teaches by **comparison** [^7]. Judging that A is better than B is faster and more consistent than writing an ideal answer. The compared answers often come from the model itself, so the feedback targets its real mistakes.

| Feedback format | Data | Notes |
| --- | --- | --- |
| **Pointwise** | $(x, y, s)$: one response and a score or thumbs up/down | Easy to collect, but raters calibrate scores differently. KTO [^9] trains on binary labels. |
| **Pairwise** | $(x, y_w, y_l)$: chosen and rejected responses | The most common format, used by RLHF and DPO. |
| **Listwise** | $y_1 \succ y_2 \succ \dots \succ y_K$ | One ranking yields $K(K-1)/2$ pairs. InstructGPT ranked 4–9 responses per prompt [^10]. |

There are two main ways to use this data.

**RLHF** [^10] has two steps. First, train a **reward model** $r_\phi(x, y)$ so that $r_\phi(x, y_w) > r_\phi(x, y_l)$; it is usually an LLM or encoder with a scalar output. Then use RL, such as PPO, to maximize that reward while staying close to $\pi_{\text{ref}}$, a frozen copy of the SFT model. The weight $\beta$ sets how close:

$$\max_{\theta} \; \mathbb{E}_{x \sim \mathcal{D}} \Big[ \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \big[ r_\phi(x, y) \big] - \beta \, D_{\text{KL}}\big( \pi_\theta(\cdot \mid x) \,\Vert\, \pi_{\text{ref}}(\cdot \mid x) \big) \Big]$$

RLHF needs the reward model because labels cover only the responses that were collected. As the policy changes, it writes new ones, and asking humans to judge each of them is impractical.

**DPO** [^8] trains no *separate* reward model and needs no RL loop. It treats each pair as a classification problem: raise the log-probability of $y_w$ relative to $y_l$, with both measured against the reference policy:

$$L_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

Here $\sigma$ is the logistic function, and the scaled log-ratios act as an *implicit* reward. The pairs can be sampled from the SFT model, as in the figure, or come from an existing dataset.

> [!CAUTION]
> **Reward hacking.** A reward model is an imperfect stand-in for people. Without the KL penalty, the policy can find answers that score well but are not better. Labels are also noisy and can favor long or confident-sounding answers.

### 1.5. Reasoning and distillation

**Reasoning** training targets multi-step tasks such as math and code. There are two routes:

- **SFT:** learn from worked solutions, often written as a *chain of thought*.
- **RL with verifiable rewards:** generate solutions and reward the ones that check out. A correct final answer is enough; no one has to annotate each step [^11].

**Distillation** trains a student model to match a stronger teacher's outputs. Section [2.6](#on-policy-distillation) covers the on-policy version.

## 2. Reinforcement Learning with LLMs {#rl}

> [!TIP]
> Let the model answer, score the answer, then make better-than-expected answers more likely and worse ones less likely.

```mermaid
flowchart LR
    P["Prompt x"]:::state --> L["LLM policy<br/>samples response y"]:::llm
    L --> R["Score y: reward<br/>model or verifier"]:::tool
    R --> D{"Compare with<br/>baseline"}:::decision
    D -- "better: raise probability" --> U["Update<br/>policy"]:::llm
    D -- "equal: no direct push" --> U
    D -- "worse: lower probability" --> U
    U -. "sample again" .-> L
    classDef state fill:#dbeafe,stroke:#2563eb,color:#111
    classDef llm fill:#ede9fe,stroke:#7c3aed,color:#111
    classDef tool fill:#dcfce7,stroke:#16a34a,color:#111
    classDef decision fill:#fef3c7,stroke:#d97706,color:#111
```

| RL term | In an LLM |
| --- | --- |
| **State** $s_t = (x, a_{<t})$ | The prompt and the tokens generated so far |
| **Action** $a_t$ | The next token |
| **Policy** $\pi_\theta(a_t \mid s_t)$ | The model's next-token distribution, with weights $\theta$ |
| **Reward** $R(x, y)$ | A score for the full response $y = (a_1, \dots, a_T)$ |
| **Rollout** | One sampled response |

### 2.1. Where rewards come from

| Approach | Reward source | Example |
| --- | --- | --- |
| **RLHF** (human feedback) | A reward model trained on preferences [^10] | Which response is more helpful? |
| **RLVR** (verifiable rewards) | An automatic checker [^11] | Does the code pass its tests? |

Either source works with PPO or GRPO, and they can be combined.

Reward models are commonly trained with the **Bradley-Terry model** [^32]:

- **Definition:** every response gets a score, and the gap between two scores sets the probability that the first is preferred ($\succ$) to the second:

$$P(y_w \succ y_l \mid x) = \frac{e^{r_\phi(x, y_w)}}{e^{r_\phi(x, y_w)} + e^{r_\phi(x, y_l)}} = \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)$$

- **Function:** it turns "this answer is better than that one" labels into a numeric reward for any single response. Training minimizes $-\log P(y_w \succ y_l \mid x)$ over the labeled pairs. DPO [^8] uses the same model with its implicit reward.
- **Properties:**
  - *Only the gap matters.* A gap of 0 gives 50%, 1 gives about 73%, and 2 gives about 88%. Adding the same constant to both scores changes nothing, so a score only has meaning relative to other responses to the same prompt.
  - *Preferences are transitive.* If A is favored over B and B over C, then A is favored over C. The model cannot represent circular preferences, and its basic form has no ties.

### 2.2. Policy gradients

The goal is to maximize the expected reward over prompts and sampled responses:

$$J(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}[R(x,y)]$$

![Expectation in RL: the general case takes the expected trajectory reward under the policy, while for LLMs it takes the expected reward of a response sampled from the LLM for a prompt drawn from the training prompts]({{ site.baseurl }}/assets/images/Research/rl-expectation-general-vs-llm.png)

*Source: Stanford CS 224R: Deep Reinforcement Learning.*

Its gradient can be estimated by sampling [^18]:

$$\nabla_\theta J(\theta) = \mathbb{E}_{x,y}\left[R(x,y) \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]$$

In words: <mark>weight the gradient of every token's log-probability by the response's reward</mark>. A positive reward pushes the response's probability up, a negative one pushes it down, and a zero reward adds nothing directly. The reward is only a multiplier, so the checker does not need to be differentiable.

<details class="derivation" markdown="1">
<summary>Derivation: where the log comes from</summary>

Fix one prompt $x$. Let $p_y = \pi_\theta(y \mid x)$ be the probability of response $y$ and $r_y = R(x,y)$ its reward. Only $p_y$ depends on $\theta$.

**1. Expected reward is a weighted average** over all possible responses:

$$J_x(\theta) = \sum_y p_y r_y$$

**2. Differentiate.** Rewards are constants, so only the probabilities change:

$$\nabla_\theta J_x(\theta) = \sum_y r_y \nabla_\theta p_y$$

**3. Put the probability back.** Sampling needs a probability-weighted sum, so multiply and divide by $p_y$, then use the rule $\nabla_\theta \log p_y = (\nabla_\theta p_y)/p_y$:

$$r_y \nabla_\theta p_y = p_y r_y \frac{\nabla_\theta p_y}{p_y} = p_y r_y \nabla_\theta \log p_y$$

**4. Read the sum as an expectation:**

$$\nabla_\theta J_x(\theta) = \mathbb{E}_{y \sim p}\left[r_y \nabla_\theta \log p_y\right]$$

**5. Split into tokens.** A response's probability is a product over tokens, and the log turns it into a sum:

$$\log \pi_\theta(y \mid x) = \log \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t) = \sum_{t=1}^{T} \log \pi_\theta(a_t \mid s_t)$$

Averaging over training prompts gives $\nabla_\theta J(\theta)$.

**Check with two responses.** Let $\theta$ itself be the probability of the correct response (reward 1); the other response has reward 0. Then $J_x(\theta) = \theta$, whose derivative is 1. At $\theta = 0.25$, the correct response has log derivative $1/\theta = 4$, so the expected sampled gradient is $0.25 \times 4 + 0.75 \times 0 = 1$. The two agree.

</details>

In practice, we average $N$ sampled gradients $g_i = R_i \nabla_\theta \log \pi_\theta(y_i \mid x_i)$. That plain estimator has four problems, which motivate the methods below:

| Problem | Why it happens |
| --- | --- |
| **High variance** | Rewards and sampled tokens are both noisy. Error shrinks as $1/\sqrt{N}$, so halving it takes four times as many rollouts. |
| **Sparse credit** | Every token shares one final reward. If it is 0, the response adds no gradient, even if its early steps were useful. |
| **Expensive sampling** | A response of $T$ tokens needs $T$ sequential decoding steps, and old samples no longer match the updated policy. |
| **Unstable updates** | A plain gradient step does not limit how far the policy moves. |

### 2.3. PPO: compare with a baseline, then limit the step

**Proximal Policy Optimization** [^12] combines three ideas.

**1. Advantage.** A learned **critic** $V_\psi(s_t)$ predicts the remaining reward. The advantage is what happened minus what was expected, $\hat A_t \approx G_t - V_{\psi}(s_t)$, where $G_t$ is the sampled return. A return of 1 is worth 0.8 if the critic expected 0.2, but only 0.1 if it expected 0.9. Subtracting this baseline reduces variance, and **GAE** tunes the bias–variance balance [^13].

**2. Reuse.** Generation is expensive, so PPO takes several updates per batch. The **importance ratio** corrects for the policy having changed since the batch was sampled:

$$\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}$$

**3. Clipping.** The objective stops rewarding changes once the ratio leaves $[1-\epsilon, 1+\epsilon]$ in the direction the advantage favors:

$$L_{\text{clip}}(\theta) = \mathbb{E}_t\left[\min\left(\rho_t\hat{A}_t,\; \operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$

With $\epsilon = 0.2$, raising a good token (positive advantage) earns nothing more past $\rho_t = 1.2$, and lowering a bad one (negative advantage) earns nothing more below $\rho_t = 0.8$. This discourages large updates but is not a hard limit.

> [!NOTE]
> **Old policy or reference policy?** $\pi_{\text{old}}$ is refreshed for every batch and is used in the ratio. $\pi_{\text{ref}}$ stays frozen and is used in the KL penalty that limits drift from the initial model [^10].

> [!WARNING]
> A typical PPO-based RLHF setup keeps four models: the policy and critic (trained), plus the reward and reference models (frozen). GRPO removes the critic.

### 2.4. GRPO: let the group be the baseline

**Group Relative Policy Optimization** [^14] samples $G$ responses to the same prompt and scores them against each other. With **outcome supervision**, each response gets one final reward $R_i$, which is normalized by the group's mean $\bar{R}$ and standard deviation $\sigma_R$:

$$\hat{A}_{i,t} = \frac{R_i - \bar{R}}{\sigma_R + \delta}$$

The small constant $\delta > 0$ avoids division by zero. Rewards $[1, 0, 1, 0]$ become advantages of about $[1, -1, 1, -1]$.

| | PPO | GRPO with outcome supervision |
| --- | --- | --- |
| **Baseline** | Learned critic | Group mean reward |
| **Advantage** | Varies by token (usually GAE) | Same for every token in a response |
| **Trained models** | Policy and critic | Policy only |
| **Extra cost** | Critic memory and training | Several responses per prompt |

The same paper also describes **process supervision**, which scores each reasoning step, so advantages can differ between tokens.

Both methods clip policy ratios, and the original GRPO objective also includes a reference KL penalty. With outcome supervision, two weaknesses remain. Every token in a response gets the same credit, and a group with identical rewards has zero advantage, so it teaches nothing about the task. Only the KL term, if enabled, still contributes to the update.

### 2.5. DAPO: fixes for long reasoning responses

**DAPO** [^17] builds on GRPO and makes four changes:

| Problem | Change | Effect |
| --- | --- | --- |
| Responses become too similar (*entropy collapse*) | **Clip-Higher** | A higher upper clip lets unlikely but useful tokens gain probability. |
| Every response in a group gets the same reward | **Dynamic sampling** | Drops all-correct and all-wrong groups, and samples until the batch is full. |
| Tokens in long responses count less | **Token-level loss** | Averages over all tokens instead of per response. |
| Truncated responses add noisy failure labels | **Overlong reward shaping** | Masks truncated responses and adds a gradual length penalty near the limit. |

DAPO also drops the reference KL penalty. Each response still shares a single advantage across its tokens.

### 2.6. On-policy distillation {#on-policy-distillation}

Here the student writes the response and the teacher grades **every token** [^15]:

1. Sample a response from the student.
2. At each prefix $s_t$, get the teacher's next-token distribution.
3. Update the student to reduce its divergence from the teacher.

One common choice is **reverse KL**, which discourages the student from picking tokens the teacher finds unlikely:

$$D_{\text{KL}}\big(\pi_\theta \,\Vert\, \pi_{\text{T}}\big) = \sum_a \pi_\theta(a \mid s_t) \log \frac{\pi_\theta(a \mid s_t)}{\pi_{\text{T}}(a \mid s_t)}$$

Unlike a single final reward, this gives <mark>dense feedback on prefixes the student actually visits</mark>. It needs the teacher's token probabilities, and results depend on the teacher's quality and the student's capacity.

Two variants change who the teacher is:

- **Self-distillation:** one model plays both roles. The teacher copy also sees the reference solution; the student copy sees only the problem [^19].
- **Multi-teacher:** train a separate RL teacher per domain, then send each prompt to the matching teacher to combine their skills in one student [^20].

## 3. LLM Systems {#systems}

> [!TIP]
> Two things run out: GPU memory and compute. The arithmetic is often not the slowest part; moving data to where it happens is.

### 3.1. FlashAttention

For $n$ tokens with head dimension $d$, attention computes

$$O = \text{softmax}(QK^\top / \sqrt{d})\, V$$

A conventional implementation writes the full $n \times n$ score and probability matrices to **HBM**, the GPU's large but slower memory. **FlashAttention** never does. It loads blocks of $Q$, $K$, and $V$ into **SRAM**, which is small and fast, and computes each block's scores and probabilities there. After each block, it writes only the partial output and a few softmax statistics back to HBM. This is called **tiling**.

![FlashAttention: the GPU memory hierarchy (small, fast SRAM above larger, slower HBM and CPU DRAM), blocks of Q, K, and V copied from HBM to SRAM for computation with the output written back to HBM, and the GPT-2 attention runtime compared with PyTorch]({{ site.baseurl }}/assets/images/Research/flash-attention.png)

*Source: [Dao et al., 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135).*

**The obstacle is softmax**, which seems to need every score at once. For one query with scores $s_i$ and values $v_i$, the output is a ratio of two sums:

$$o = \frac{\sum_i e^{s_i - m}v_i}{\sum_i e^{s_i - m}} = \frac{N}{D}, \qquad m = \max_i s_i$$

Subtracting the maximum $m$ leaves the ratio unchanged and stops the exponentials from overflowing. **Online softmax** keeps running values of $m$, $N$, and $D$. When a new score raises the maximum, it rescales the old sums by $\alpha$:

$$
\begin{aligned}
m_{t+1} &= \max(m_t, s_{t+1}), \qquad \alpha_t = e^{m_t - m_{t+1}} \\
N_{t+1} &= \alpha_t N_t + e^{s_{t+1} - m_{t+1}} v_{t+1} \\
D_{t+1} &= \alpha_t D_t + e^{s_{t+1} - m_{t+1}}
\end{aligned}
$$

Each score can be thrown away once it is added. The same logic applies to whole blocks, which the GPU processes in parallel. A NumPy demo for one query, which needs at least one finite score:

```python
import numpy as np

def online_attention(scores, values):
    m, N, D = -np.inf, 0.0, 0.0       # running max, numerator, denominator
    for s, v in zip(scores, values):
        if s == -np.inf:              # masked position: contributes nothing
            continue
        m_new = max(m, s)
        alpha = np.exp(m - m_new)     # rescale old sums to the new max
        w = np.exp(s - m_new)
        N, D, m = alpha * N + w * v, alpha * D + w, m_new
    return N / D

rng = np.random.default_rng(0)
s, V = 1000 + rng.normal(size=8), rng.normal(size=(8, 4))  # exp(1000) overflows
s[0] = -np.inf                        # mask the first position
p = np.exp(s - s.max())
assert np.allclose(online_attention(s, V), (p / p.sum()) @ V)
```

**In the backward pass**, FlashAttention rebuilds the attention probabilities block by block from the saved softmax statistics, instead of storing them. The extra computation costs less than the HBM traffic it avoids.

> [!IMPORTANT]
> FlashAttention is **exact**, up to floating-point rounding, and still takes $O(n^2 d)$ arithmetic. The speedup comes from less memory traffic. The extra memory, beyond inputs and output, drops from $O(n^2)$ to $O(n)$.

### 3.2. Distributed training

| Strategy | What is split | What each GPU holds |
| --- | --- | --- |
| **Data parallelism** | The batch | A full copy of the parameters, gradients, and optimizer states; gradients are averaged across GPUs |
| **ZeRO** [^21] | The batch, plus more training state at each stage. **Stage 1:** optimizer states. **Stage 2:** also gradients. **Stage 3:** also parameters. | A shard of whatever its stage splits, and a full copy of the rest |
| **Tensor parallelism** [^22] | The work inside a layer, such as attention heads or FFN matrices | A slice of every layer |
| **Pipeline parallelism** | The layers | A group of consecutive layers |

> [!WARNING]
> Splitting saves memory but adds communication. Tensor parallelism is especially demanding, because GPUs exchange results inside every layer.

### 3.3. Inference optimization {#inference-optimization}

- **KV caching** stores the keys and values of earlier tokens, so each step computes them only for the new token. The cache grows with sequence length, which makes long contexts expensive to serve. In the animation, purple marks what comes from the cache: without it, every step recomputes attention for all tokens; with it, only for the newest one.

  ![KV caching over four generation steps: without a cache, the queries, keys, and values of all tokens are recomputed at each step; with a cache, only the newest token's query, key, and value are computed, and earlier keys and values are reused]({{ site.baseurl }}/assets/images/Research/kv-caching.gif)

  *Source and further reading: [João Lages. Transformers KV Caching Explained](https://medium.com/@joaolages/kv-caching-explained-276520203249).*

- **Speculative decoding** lets a small draft model propose several tokens, which the target model checks in one parallel pass. The acceptance rule keeps the target model's output distribution unchanged. The original paper reports a 2–3× speedup on T5-XXL [^23]. If the draft is often rejected, the gain disappears.

## 4. AI Agents {#agents}

On its own, an LLM knows only what it saw before its training cutoff, and it can only produce output. An **agent** addresses both limits by running the model in a loop with tools.

```mermaid
flowchart LR
    C["Goal, context,<br/>and memory"]:::state --> M["LLM reasons<br/>about next step"]:::llm
    M --> D{"Tool<br/>needed?"}:::decision
    D -- "limit reached" --> X["Stop or<br/>ask a human"]:::stop
    D -- "no" --> A["Final<br/>answer"]:::tool
    D -- "yes" --> T["Harness validates<br/>and runs tool"]:::tool
    C ~~~ T
    T -- "observation" --> C
    classDef state fill:#dbeafe,stroke:#2563eb,color:#111
    classDef llm fill:#ede9fe,stroke:#7c3aed,color:#111
    classDef tool fill:#dcfce7,stroke:#16a34a,color:#111
    classDef decision fill:#fef3c7,stroke:#d97706,color:#111
    classDef stop fill:#fee2e2,stroke:#dc2626,color:#111
```

> [!IMPORTANT]
> **Agent = model + harness.** The harness is everything except the model: context, tools, memory, control flow, and permissions.

### 4.1. Retrieval (RAG)

Why not paste everything into the prompt? Context windows are finite, with limits that vary by model. Models also get distracted by irrelevant text, and every input token costs money. **Retrieval-augmented generation** [^25] adds only the relevant pieces.

```mermaid
flowchart LR
    Q["Query"]:::state --> S["Retrieve<br/>candidates"]:::tool
    K[("Chunked<br/>documents")]:::state --> S
    S --> R["Rerank<br/>by relevance"]:::tool
    R --> G["Augment prompt<br/>with top chunks"]:::state
    G --> L["LLM generates<br/>answer"]:::llm
    classDef state fill:#dbeafe,stroke:#2563eb,color:#111
    classDef llm fill:#ede9fe,stroke:#7c3aed,color:#111
    classDef tool fill:#dcfce7,stroke:#16a34a,color:#111
```

1. **Index.** Collect documents, split them into chunks (often of fixed size), and embed each chunk. New documents can be added later.
2. **Retrieve.** Find candidates quickly by meaning (embedding similarity), by keyword (**BM25**), or with a hybrid of both. For embedding search, the query and chunks are encoded separately, so chunk embeddings can be computed ahead of time.
3. **Rerank.** A **cross-encoder** reads the query and a chunk *together* and scores their relevance. This is slower but usually more accurate, so it runs only on the candidates.
4. **Augment and generate.** Put the best chunks in the prompt and let the model answer.

Retrieval is scored per query, then averaged over queries [^31]:

| Metric | Question it answers | How to compute it |
| --- | --- | --- |
| **Recall@k** | Did we find the relevant chunks? | Relevant chunks in the top k ÷ all chunks judged relevant |
| **Precision@k** | Is the top k free of noise? | Relevant chunks in the top k ÷ k |
| **RR@k** | How soon does the first relevant chunk appear? | 1 ÷ its rank, or 0 if it is not in the top k |
| **nDCG@k** | Are the most relevant chunks ranked first? | Sum of rank-discounted relevance in the top k ÷ that sum for the ideal ranking |

> [!NOTE]
> Coding agents often use `grep` instead of RAG. Code has exact names to search for, and there is no index to keep up to date. My [RAG notes]({{ site.baseurl }}/research/rag) cover embeddings and the pipeline in more depth.

### 4.2. Tool calling

RAG supplies facts, but the model still cannot *do* anything. With tools such as web search, a calculator, or email, a call takes three steps:

1. The model **proposes** a call: a function and its arguments.
2. The harness checks the call and **runs** it.
3. The model reads the **result** and continues.

Models learn this through **SFT** on tool-use examples or through **prompting** with tool descriptions. With many tools, similar ones get confused, so a **router** can first select a few based on the query, conversation, and settings.

#### Model Context Protocol (MCP)

**MCP** [^26] is a standard way to connect tools and data to LLM applications, so one server can work with many of them.

![Model Context Protocol: a user request goes to Claude Desktop (the host), whose MCP client exchanges JSON-RPC messages with a book provider MCP server that exposes tools (find, recommend), prompts (find by title, recommend by taste), and resources (personal collection, top books)]({{ site.baseurl }}/assets/images/Research/mcp-client-server.svg)

- **Host:** the application the user interacts with, such as Claude Desktop. It creates one client per server.
- **Client:** talks to exactly one server. Since the July 2026 revision, MCP is stateless: each request carries its own protocol version and capabilities.
- **Server:** offers **tools** the *model* calls, **prompts** the *user* selects, and **resources** the *application* reads.

For the request in the figure, the model proposes calling `recommend`, and the MCP client sends the request. The two `_meta` fields shown are required on every request:

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "recommend",
    "arguments": { "genre": "poetry", "reader": "teddy bear" },
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {}
    }
  }
}
```

> [!WARNING]
> **Every tool costs tokens on every model call.** Its name, description, and argument schema are sent each time, even if the model never uses it.

**Prompt caching** reduces this cost [^33]. When a request starts with exactly the same tokens as a recent one, the provider can reuse the attention key and value vectors ($K$ and $V$) it already computed for them, and process only the rest. This is the [KV cache](#inference-optimization) from 3.3, kept between requests; it has nothing to do with the key-value pairs in a tool's JSON schema. So put what rarely changes first:

```text
tool definitions → system prompt → conversation so far → new message
└────────────── same as last time: reused ───────────┘   └ computed ┘
```

Reuse stops at the first difference. Adding, editing, or reordering a tool changes the start of the prompt, so everything from that point on must be computed again. A router that picks different tools for each query can therefore cancel the savings. Cached tokens are cheaper, but they still take up space in the context window.

### 4.3. Harness engineering

| Part | What it does |
| --- | --- |
| **Control loop** | **ReAct** [^27] alternates reasoning and acting: think, call a tool, observe, repeat. |
| **Context compaction** | Frees space in a long conversation by deleting old content, keeping a sliding window, or summarizing. A useful summary keeps progress, constraints, remaining work, and references. |
| **Memory** | Short-term memory lives in the current context. Long-term memory is saved outside it and loaded when needed. |
| **Sub-agents** | Handle well-defined, independent subtasks. They need not talk to each other; each reports back to the main agent. |
| **Agent-to-agent communication** | **A2A** [^28] is an open protocol for agents to work together, as MCP is for tools. |

## 5. Trade-offs and Failure Modes

> [!CAUTION]
> **Agent loops can amplify small errors.** A wrong tool result goes back into the context and shapes every later step. Set limits on steps and cost, validate tool calls, and ask for approval before irreversible actions.

- **Fine-tuning is a poor way to add changing facts.** Try prompting or RAG first; fine-tune for behavior and format.
- **RL optimizes the reward you wrote, not the one you meant.** Verifiable rewards are harder to game, but they exist only for checkable tasks.
- **A longer context is not always a better one.** It costs more to serve, and models can miss evidence placed in the middle [^24].
- **RAG is limited by retrieval.** If the right chunk is not found, the model may still answer confidently. Measure retrieval separately from the final answer.

## 6. Review and Open Questions

**Key takeaways**

- Pre-training, SFT, and preference tuning differ mainly in their *signal*: the next token, a good example, or a comparison.
- PPO, GRPO, and DAPO share one idea: reinforce responses that beat a baseline. They differ in the baseline and in how they keep updates stable.
- An agent's abilities come from both the model and the harness, so either one can be the thing to fix.

**Still curious about**

- Could an LLM application be extended to federated training with [Flower](https://flower.ai/)?
- When does on-policy distillation beat RL with verifiable rewards for the same compute?

## References {#references}

[^1]: [Xiong et al., 2024. Effective Long-Context Scaling of Foundation Models](https://arxiv.org/abs/2309.16039)

[^2]: [Chen et al., 2023. Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595)

[^3]: [Hu et al., 2022. LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)

[^4]: [Dettmers et al., 2023. QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)

[^5]: [Schulman and Thinking Machines Lab, 2025. LoRA Without Regret](https://thinkingmachines.ai/blog/lora/)

[^6]: [Biderman et al., 2024. LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673)

[^7]: [Mastering Preference Tuning for LLMs: Strategies, Benefits, and a Practical Guide](https://medium.com/@aniqramzan5758/mastering-preference-tuning-for-llms-strategies-benefits-practical-guide-166efcc25e2e)

[^8]: [Rafailov et al., 2023. Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)

[^9]: [Ethayarajh et al., 2024. KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306)

[^10]: [Ouyang et al., 2022. Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155)

[^11]: [DeepSeek-AI, 2025. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)

[^12]: [Schulman et al., 2017. Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)

[^13]: [Schulman et al., 2015. High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)

[^14]: [Shao et al., 2024. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)

[^15]: [Agarwal et al., 2024. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)

[^16]: [Guo and Dou, 2026. Reinforcement Learning for Large Language Models (Georgia Tech CS8803 lecture slides)](https://cocoxu.github.io/CS8803-LLM-spring2026/presentations/2026-03-04/grpo-dapo-and-understanding-r1-zero-like-training.pdf)

[^17]: [Yu et al., 2025. DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)

[^18]: [OpenAI Spinning Up. Part 3: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)

[^19]: [Zhao et al., 2026. Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://arxiv.org/abs/2601.18734)

[^20]: [Ma et al., 2026. MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training](https://arxiv.org/abs/2606.30406)

[^21]: [Rajbhandari et al., 2019. ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)

[^22]: [Shoeybi et al., 2019. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)

[^23]: [Leviathan et al., 2023. Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)

[^24]: [Liu et al., 2023. Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172)

[^25]: [Lewis et al., 2020. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)

[^26]: [Model Context Protocol specification, revision 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28)

[^27]: [Yao et al., 2022. ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)

[^28]: [Agent2Agent (A2A) Protocol](https://a2a-protocol.org/)

[^29]: [Grattafiori et al., 2024. The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)

[^30]: [Hugging Face TRL documentation. SFT Trainer: Train on completion only](https://huggingface.co/docs/trl/en/sft_trainer#train-on-completion-only)

[^31]: [ir-measures documentation. Measures](https://ir-measur.es/en/latest/measures.html)

[^32]: [Bradley and Terry, 1952. Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons](https://doi.org/10.1093/biomet/39.3-4.324)

[^33]: [Claude API documentation. Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
