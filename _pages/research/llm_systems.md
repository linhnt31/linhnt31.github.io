---
title: How LLMs Work
layout: default
permalink: /research/llm_systems
published: true
---

# How LLMs Work

This note is inspired by [Stanford CME295 Transformers & LLMs | Autumn 2026 course](https://cme295.stanford.edu/syllabus/). The RL discussion also draws on Guo and Dou's lecture on PPO, GRPO, and DAPO [^16].

You can refer to my previous post on <a href="{{site.baseurl}}/research/transformer_llms"><strong>How Transformer LLMs Work</strong></a> to understand more about Transformers, its concepts, and variants.

## 1. LLM Training



### 1.1. Pre-training

- In traditional ML, we will train the model from scratch given a learning task.

    + Then, we have **transfer learning**, which trains a big model and re-use it for another task.

- **LLM training (for a decoder)**: Pre-training -> Mid-training -> Long-context training

    + ***Pre-training***: train the LLM to learn patterns of language and code by predicting the next token. Training is measured by cross-entropy loss, often reported as bits-per-byte (BPB), a tokenizer-agnostic metric.

        + *Mid-training*: aims to inject more (*curated*) targeted *high-quality* data aligned with some tasks/use cases.

        + *Long-context training*: pre-training typically uses sequences of only a few thousand tokens (e.g., 4K–8K), but many use cases need inputs of tens of thousands of tokens or more. This stage continues training on long documents to extend the context window (e.g., to 128K) and teach the model to use information across long distances. A common technique is to adjust RoPE (e.g., increasing its base frequency [^1] or interpolating positions [^2]) so that positional encodings generalize to longer sequences.

        > All three stages are **self-supervised**: the labels are simply the next tokens in the data itself, so no human annotation is needed. After these stages, we get a **base model**. It treats any input as the beginning of a document and generates what would most likely come next in a document like those in its training data. It has broad knowledge but does not treat the input as a request to respond to, which is what fine-tuning addresses.

### 1.2. Supervised fine-tuning (SFT)

- **SFT** changes the model behavior by **updating its weights** on labeled examples, unlike prompting, which changes behavior without touching the weights.

    + *Strategy*: 

        + Collect input/output pairs that demonstrate the desired behavior (aka SFT data), formatted with a chat template that marks each role (e.g., user vs. assistant).

        + Train with the same next-token prediction objective *on the full sequence (prompt + response)*, but *compute the loss only on the response tokens*. The model still reads the prompt as context, but it is not graded on predicting the prompt's tokens, since at inference time the user writes the prompt and the model only needs to write the response.

        + Special case: *instruction tuning*, where the inputs are natural-language instructions covering many diverse tasks, so the model learns to follow instructions in general rather than to solve one task. For chat LLMs, the two terms are often used interchangeably.

- *Challenges*: a) data quality matters, b) the model may generalize poorly to prompts unlike those in the SFT data, c) full fine-tuning is memory-hungry, since gradients and optimizer states must be stored for every parameter (this motivates LoRA below), d) *catastrophic forgetting*: the model can lose some general abilities learned in pre-training.

**From demonstrations to feedback.** SFT trains on reference prefixes; generation uses the model's own earlier tokens, so mistakes can lead to unfamiliar prefixes and compound (*exposure bias*). On-policy RL learns from self-generated attempts and directly optimizes the chosen reward [^16].

### 1.3. Parameter-efficient fine-tuning with LoRA

- **LoRA (Low-Rank Adaptation)** [^3] fine-tunes only a small fraction of the parameters and often performs close to full fine-tuning. It **freezes** the pre-trained weights and learns only a low-rank **update** to them, rather than approximating the weight matrix itself.

    > In practice, it is recommended to apply LoRA to the FFN (MLP) layers of the Transformer, or to all linear layers. The original LoRA paper applied it only to the attention projections ($W^Q$ and $W^V$), but later work found that attention-only LoRA underperforms [^4] [^5].

- *Formulation*: for a pre-trained weight matrix $W_0 \in \mathbb{R}^{d \times k}$, full fine-tuning learns an update $\Delta W$ of the same size. LoRA instead factorizes the update into the product of two small matrices:

    $$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} BA, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k)$$

    so the forward pass for an input $x$ becomes

    $$h = W_0 x + \frac{\alpha}{r} BAx$$

    where $W_0$ is frozen, only $A$ and $B$ are trained, $r$ is the rank, and $\alpha$ is a scaling hyperparameter.

- *Initialization*: $A$ is initialized randomly and $B = 0$, so $\Delta W = BA = 0$ at the start and training begins exactly from the pre-trained model.

- *Parameter savings*: the update needs $r(d + k)$ trainable parameters instead of $dk$. For example, with $d = k = 4096$ and $r = 8$, that is $65{,}536$ instead of $16{,}777{,}216$ parameters (about $0.4\%$). Since gradients and optimizer states are stored only for $A$ and $B$, training memory drops sharply.

- *No inference overhead*: after training, the update can be merged into the weights, $W = W_0 + \frac{\alpha}{r} BA$, so the fine-tuned model has the same size and speed as the original.

- *Why it works*: the LoRA paper hypothesizes that the weight change needed to adapt a pre-trained model has a low "intrinsic rank", so a rank-$r$ update captures most of it.

- *Trade-off*: on tasks that require learning a lot of new knowledge (e.g., large-scale code or math training), LoRA can underperform full fine-tuning. In return, it tends to forget less of what the model learned in pre-training [^6].

### 1.4. Preference Tuning

![LLM training pipeline: self-supervised pre-training produces a base model, supervised fine-tuning produces the SFT model, and DPO uses preference data sampled from the SFT model to produce the aligned model]({{ site.baseurl }}/assets/images/Research/llm-training-pipeline-dpo.svg)

- **Idea**: SFT shows the model *what* to do by imitating example responses, while preference tuning shapes *how* it behaves by learning from comparisons between better and worse responses. This steers its responses toward being helpful, polite, safe, and high-quality [^7].

    + *Advantages*: a) comparing is easier than generating: judging that response A is better than B is faster and more consistent for annotators than writing an ideal response from scratch, as SFT requires, b) annotators do not need to write high-quality responses themselves, which is costly and hard to scale, c) the responses come from the model itself, so the feedback targets the mistakes the model actually makes.

    + *How to get the preference data*: given a prompt $x$ and a response $y$, feedback can be collected in three formats:

        + *Pointwise*: each response is judged on its own, giving $(x, y, s)$, where $s$ is a score (e.g., a 1–7 rating) or a binary label (e.g., thumbs up/down). It is simple to collect, but absolute scores are noisy because each annotator calibrates them differently. Some methods, such as KTO [^9], train directly on binary labels.

        + *Pairwise*: two responses to the same prompt are compared, giving $(x, y_w, y_l)$, where $y_w \succ y_l$ means $y_w$ (the *chosen* response) is preferred over $y_l$ (the *rejected* response). This is the most common format and the one used by RLHF and DPO.

        + *Listwise*: $K$ responses to the same prompt are ranked, $y_1 \succ y_2 \succ \dots \succ y_K$. A ranking can be split into $\binom{K}{2} = K(K-1)/2$ pairs, so one annotation yields many pairwise comparisons. For example, InstructGPT had annotators rank between 4 and 9 responses per prompt [^10].

    + *Challenges*: a) preference labels are noisy, since annotators often disagree on which response is better, b) the labels can carry biases, such as favoring longer or more confident-sounding responses, c) the labels cover only the responses in the dataset. As the model trains, it produces new responses that no one has labeled, and asking humans to judge each one is impractical. This motivates RLHF below, which trains a *reward model* on the preference data to stand in for human judgment and score any new response.

- **Preference Tuning Strategies**

    + ***Reinforcement Learning from Human Feedback (RLHF)***: the standard pipeline starts with an SFT model, then aligns it with human preferences in two stages [^10].

        + **Step 1 (Reward modelling)**: train a separate *reward model* on human *pairwise preference data*. After this step, we will know what response is good or bad.

            + *Reward model*: can be a LLM with classification head, or encoder-only (e.g., BERT).
            
            + *Training data*: comparisons $(x, y_w, y_l)$, where humans prefer response $y_w$ over $y_l$ for the same prompt $x$.

            + *Input when scoring*: a prompt-response pair $(x, y)$.

            + *Output*: a scalar reward $r(x, y)$ reflecting predicted human preference. Training encourages $r(x, y_w) > r(x, y_l)$.

        + **Step 2 (Reinforcement learning)**: starting from the SFT model, fine-tune the LLM (the *policy* $\pi_\theta$) with an RL algorithm such as *Proximal Policy Optimization (PPO)*. The objective is to maximize the reward while staying close to a frozen copy of the SFT model, $\pi_{\text{ref}}$:

            $$\max_{\theta} \; \mathbb{E}_{x \sim \mathcal{D}} \left[ \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)} \big[ r_\phi(x, y) \big] - \beta \, \mathbb{D}_{\text{KL}}\big[ \pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x) \big] \right]$$

            where $r_\phi$ is the reward model from Step 1 and $\beta$ controls how strongly the policy is kept close to $\pi_{\text{ref}}$.

            + *Reward term*: repeatedly sample responses $y$ from the current policy for prompts $x$, score them with the reward model (whose weights stay frozen), and update the policy so that higher-reward responses become more likely.

            + *KL penalty*: keeps the policy close to $\pi_{\text{ref}}$. Without it, the policy can exploit flaws in the imperfect reward model (*reward hacking*), producing responses that score high but are not actually better, or drifting into unnatural text.

    + ***Direct Preference Optimization (DPO)*** [^8]: skips the separate reward model and the RL loop, and instead fine-tunes the SFT model directly on the preference pairs $(x, y_w, y_l)$ in a *supervised-learning* manner.

### 1.5. Reasoning

- **Goal:** improve success on tasks requiring multiple reasoning steps, such as math and code.
- **SFT route:** learn from worked solutions, often written as a *chain of thought (CoT)*.
- **RLVR route:** generate candidate solutions and reward verifiable success. A correct final answer can be scored without annotating every intermediate step [^11]. Section 2 explains how PPO and GRPO turn these scores into policy updates.

### 1.6. Distillation

- Idea: Fix the model behavior (student) with a stronger model's outputs (teacher).

- On-policy self-distillation:

- Multi-teacher on-policy distillation:

## 2. Reinforcement Learning (RL) with LLMs

**Training loop:** sample responses, score them, estimate advantages, update the policy, and repeat. A sampled response is often called a *rollout*. For a prompt $x$ and response $y = (a_1, \dots, a_T)$:

- **State** $s_t = (x, a_{<t})$: the prompt and tokens generated so far.
- **Action** $a_t$: the next token.
- **Policy** $\pi_\theta(a_t \mid s_t)$: the LLM's next-token distribution, controlled by weights $\theta$.
- **Reward** $R(x,y)$: a score for the response. Here we start with a reward given at the end of generation.

### 2.1. Types of reward

| Approach | Reward source | Example |
| --- | --- | --- |
| **RLHF**: RL from human feedback | A reward model trained on human preferences [^10] | Which response is more helpful? |
| **RLVR**: RL with verifiable rewards | An automatic correctness checker [^11] | Does the answer match the solution, or does the code pass tests? |

The **Bradley-Terry model** converts reward-score differences into pairwise preference probabilities to train a reward model. Reward sources can be combined, and either can be used with PPO or GRPO.

### 2.2. Policy gradients

Ignoring regularization, maximize expected reward over training prompts $x \sim \mathcal{D}$ and sampled responses:

$$J(\theta) = \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}[R(x,y)]$$

**Fix one prompt first.** To avoid two expectations at once, consider a single prompt $x$. Write $p_y = \pi_\theta(y \mid x)$ for the probability of response $y$, and $r_y = R(x,y)$ for its reward. The probabilities depend on the weights $\theta$; the reward function stays fixed.

**1. Expected reward is a weighted average.** For this prompt:

$$J_x(\theta) = \sum_y p_y r_y$$

Here $\sum_y$ means "add over all possible responses." Each reward is weighted by how often the model would produce that response.

**2. Differentiate the probabilities.** For a given response, its reward $r_y$ is constant, so:

$$\nabla_\theta J_x(\theta) = \sum_y r_y \nabla_\theta p_y$$

This says: changing the probability of a response changes expected reward in proportion to that response's reward.

**3. Put the probability back into the sum.** We want a probability-weighted average so we can estimate it by sampling. For $p_y > 0$, multiply and divide each term by $p_y$:

$$r_y \nabla_\theta p_y = p_y r_y \frac{\nabla_\theta p_y}{p_y} = p_y r_y \nabla_\theta \log p_y$$

The first equality inserts $p_y/p_y = 1$. The second uses the calculus rule $\nabla_\theta \log p_y = (\nabla_\theta p_y)/p_y$. **This is where the log comes from.**

**4. Read the sum as an expectation.** Summing the result gives $\sum_y p_y[r_y \nabla_\theta \log p_y]$. This has the form *probability times quantity, summed over outcomes*: exactly the definition of an expectation.

$$\nabla_\theta J_x(\theta) = \mathbb{E}_{y \sim p}\left[r_y \nabla_\theta \log p_y\right]$$

We can now sample responses from the model and average their reward-weighted log-probability gradients [^18]. Averaging these per-prompt gradients over training prompts gives $\nabla_\theta J(\theta)$. The objective remains expected reward, and the reward checker need not be differentiable.

**A two-response example.** In this toy model, let $\theta$ itself be the probability of a correct response. The only other response is incorrect, with probability $1-\theta$. Their rewards are $1$ and $0$, so $J_x(\theta)=\theta$ and its derivative is $1$.

At $\theta=0.25$, the correct response's log derivative is $\frac{d}{d\theta}\log\theta = 1/\theta = 4$:

| Response | Sampling probability | Reward | Reward times log derivative |
| --- | --- | --- | --- |
| Correct | $0.25$ | $1$ | $1 \times 4 = 4$ |
| Incorrect | $0.75$ | $0$ | $0$ |

The expected sampled gradient is therefore:

$$0.25 \times 4 + 0.75 \times 0 = 1$$

This matches the derivative of $J_x(\theta)=\theta$: the correct response appears one quarter of the time, but contributes $4$ when sampled.

**For an autoregressive LLM, the log turns the response probability's product into a sum:**

$$
\begin{aligned}
\pi_\theta(y \mid x) &= \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t), \\
\log \pi_\theta(y \mid x) &= \sum_{t=1}^{T} \log \pi_\theta(a_t \mid s_t).
\end{aligned}
$$

Substituting gives the token-level form of the policy gradient:

$$\nabla_\theta J(\theta) = \mathbb{E}_{x,y}\left[R(x,y) \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right]$$

For $N$ independent prompt-response samples, the **Monte Carlo estimate** is $\hat{g} = \frac{1}{N}\sum_{i=1}^{N}g_i$, where $g_i = R_i \nabla_\theta \log \pi_\theta(y_i \mid x_i)$ and $R_i = R(x_i,y_i)$.

![Expectation in RL: the general case takes the expected trajectory reward under the policy, while for LLMs it takes the expected reward of a response sampled from the LLM for a prompt drawn from the training prompts]({{ site.baseurl }}/assets/images/Research/rl-expectation-general-vs-llm.png)

*Source: Stanford CS 224R: Deep Reinforcement Learning.*

Four challenges motivate more practical algorithms:

- **High variance:** both rewards and sampled token choices make $g_i$ noisy. For independent, identically distributed samples with finite variance, $\operatorname{Cov}(\hat{g}) = \operatorname{Cov}(g_i)/N$. Standard errors shrink as $1/\sqrt{N}$, so halving them requires four times as many rollouts. A suitable baseline can reduce variance [^13].

- **Sparse credit:** every token term $R(x,y)\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ shares the same final reward. If $R(x,y)=0$, all these terms vanish for that rollout, including useful early steps. The estimator is unbiased, but one final score does not label each step's contribution.

- **Expensive sampling:** because $a_t \sim \pi_\theta(\cdot \mid x,a_{<t})$, a response of length $T$ needs $T$ dependent decoding steps; responses can still be batched. After an update, generally $\pi_{\theta_{\text{old}}} \neq \pi_\theta$, so reusing old responses requires distribution correction rather than treating them as fresh on-policy samples [^12].

- **Unstable updates:** plain gradient ascent uses $\theta' = \theta + \eta\hat{g}$, where $\eta$ is the learning rate. This step imposes no explicit bound on $D_{\text{KL}}\big(\pi_\theta(\cdot \mid s_t)\,\|\,\pi_{\theta'}(\cdot \mid s_t)\big)$. Large policy shifts can hurt expected reward, motivating PPO's more conservative objective [^12].

### 2.3. Proximal Policy Optimization (PPO)

PPO [^12] reduces gradient variance with an advantage baseline and enables batch reuse while discouraging excessive policy changes.

**Advantage compares what happened with what was expected.** A learned **value function** (or *critic*) $V_\psi(s_t)$ predicts the remaining reward from the current prefix. Conceptually, $\hat{A}_t \approx G_t - V_\psi(s_t)$: the sampled return $G_t$ minus that prediction. Subtracting a baseline reduces gradient variance; **Generalized Advantage Estimation (GAE)** refines the estimate to balance bias and variance [^13].

For example, a return of $1$ gives an estimated advantage of $0.8$ when the critic expected $0.2$, but only $0.1$ when it expected $0.9$.

**Reuse expensive generations.** Collect responses with a snapshot $\pi_{\text{old}}$, then hold it fixed during several updates. As the policy changes, those responses come from an older distribution. The **importance ratio** accounts for the change in each sampled action's probability:

$$\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}$$

PPO maximizes the clipped surrogate objective:

$$L_{\text{clip}}(\theta) = \mathbb{E}_t\left[\min\left(\rho_t\hat{A}_t,\; \operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$

Here $\mathbb{E}_t$ averages over sampled token positions. With clipping parameter $\epsilon = 0.2$:

| Advantage | Desired change | Where the clipped objective stops rewarding that change |
| --- | --- | --- |
| $\hat{A}_t > 0$ | Increase the token's probability | $\rho_t \geq 1.2$ |
| $\hat{A}_t < 0$ | Decrease the token's probability | $\rho_t \leq 0.8$ |

Clipping discourages excessive updates; it does not enforce a hard bound on policy change.

Generation remains sequential within a response, although responses can be batched. For a collected response, token probabilities can be evaluated in parallel using causal masking.

**Old policy versus reference policy.** The old policy is refreshed for each sampling batch. RLHF often also uses a frozen **reference policy** $\pi_{\text{ref}}$ and a KL penalty to limit drift from the initial model [^10]. A typical PPO-based RLHF setup has four model roles: the trainable policy and critic, plus frozen reward and reference models. The critic adds memory and training cost, motivating GRPO.

### 2.4. Group Relative Policy Optimization (GRPO)

GRPO [^14] replaces the critic with **a group of responses to the same prompt**. Sample $G$ responses, obtain final-response rewards $R_1, \dots, R_G$, and compare each reward with the group baseline:

$$\hat{A}_{i,t} = \frac{R_i - \bar{R}}{\sigma_R + \delta}$$

Here $\bar{R}$ and $\sigma_R$ are the group's reward mean and standard deviation; a small $\delta > 0$ avoids division by zero. Each token in response $i$ receives the same advantage.

For example, rewards $[1,0,1,0]$ give advantages approximately $[1,-1,1,-1]$: reinforce responses that outperform their group and discourage those that underperform.

| Component | PPO | GRPO with final-response rewards |
| --- | --- | --- |
| Baseline | Learned value function | Group mean reward |
| Advantage | Usually GAE, varying by token | Normalized reward, shared across a response |
| Trained during policy updates | Policy and value function | Policy only |

Both use clipped policy ratios; the original GRPO also includes a reference KL penalty. GRPO saves critic training but requires multiple responses per prompt. Final-response rewards leave token-level credit unresolved. Equal rewards also yield zero advantage; DAPO addresses this wasted-compute issue alongside exploration and response-length problems.

### 2.5. DAPO: practical changes for long reasoning responses

GRPO simplifies the baseline, but long-response training can still lose exploration, waste updates, or learn from noisy rewards. **DAPO** (*Decoupled Clip and Dynamic Sampling Policy Optimization*) addresses these problems [^17]:

| Problem | DAPO change | How it helps |
| --- | --- | --- |
| Responses become too similar (*entropy collapse*) | **Clip-Higher** | Raise the upper ratio threshold while keeping the lower threshold fixed, allowing useful, initially unlikely tokens to gain probability. |
| All responses in a group receive the same reward | **Dynamic sampling** | Filter all-correct or all-wrong groups and keep sampling until enough groups with differing rewards fill the batch. |
| Tokens in long responses receive less weight | **Token-level loss** | Average across tokens, replacing GRPO's averaging within each response and then across responses. |
| Truncation creates noisy failure labels | **Overlong reward shaping** | Mask truncated responses' losses; introduce a gradual length penalty near the limit to discourage excessive length. |

Token-level averaging changes loss weights; each response still shares a single advantage. DAPO also drops the reference KL penalty in this long-CoT setting, while clipping continues to compare the current and **old sampling policies**.

### 2.6. On-policy distillation

**On-policy distillation** uses teacher feedback on the student's own generated responses [^15]:

1. Sample a response from the student.
2. At each generated prefix $s_t$, query the teacher's next-token distribution.
3. Update the student to reduce divergence from the teacher at those prefixes.

One choice is **reverse KL**, with student $\pi_\theta$ and teacher $\pi_{\text{T}}$:

$$D_{\text{KL}}\big(\pi_\theta \| \pi_{\text{T}}\big) = \sum_a \pi_\theta(a \mid s_t) \log \frac{\pi_\theta(a \mid s_t)}{\pi_{\text{T}}(a \mid s_t)}$$

KL is asymmetric: reversing its arguments changes which distribution weights the penalty. Reverse KL discourages assigning student probability to tokens the teacher considers unlikely. On-policy distillation can also use forward KL or other divergences.

The benefit is **dense token-level feedback on prefixes the student actually visits**. This form requires teacher token probabilities; learning depends on teacher quality, student capacity, and any additional task rewards.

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

