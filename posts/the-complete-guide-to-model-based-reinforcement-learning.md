<!--
.. title: The Algorithmic Landscape of Model-Based Reinforcement Learning
.. slug: the-complete-guide-to-model-based-reinforcement-learning
.. date: 2026-07-06 09:58:19 UTC+02:00
.. tags: 
.. category: 
.. link: 
.. description: 
.. type: text
.. has_math: true
-->


<center>
<br>
<img width="100%" src='/images/mbrl/flowmbrl.png'>
<br>
</center>

<p style="font-size:0.8em">
Sequential Decision Making is the kind of problem formulation that is concerned with finding the best ordered set of commands (the term in optimal control) or actions (as called in Reinforcement Learning) to transfer a system state (composed of both environment and actor states) into a desired location in the given state space. This can be very suitable to problems such as balancing a stick on a cart, maximizing profit of ads placement, or stabilizing a mass-spring-damper system. Markov decision processes (MDPs) are one kind of sequential decision making problems that obey the Markov property (the next state is only dependent on the current state and not earlier state history). In an MDP the optimal behaviour (policy) can be either learned with Reinforcement Learning (based on interactions) or planned (based on environment models); combining both approaches of RL and Planning is one definition of MBRL.
</p>

<p style="font-size:0.8em">
In this extensive post (in two parts), we will review, categorize and contrast the prominent methods in the large field of MBRL. Different interesting stories will be told. Two different academic fields (Reinforcement Learning (part one) and Optimal Control (part two)) will be connected by their different roles and different terminology for the same concepts. Also Math will not be spared here, but just enough so you can reimplement the methods. In part two, we will provide a final code example for a path planning enhanced with MPC, A*, and RL for illustration.
</p>

<!--END_TEASER -->

<p class="more"><a href="https://www.rlbyexample.net/posts/the-complete-guide-to-model-based-reinforcement-learning/">Read more ..</a></p>

**Call for action**

If you find the post helpful, consider clapping for it, sharing it on your social media, or writing your feedback below. Also we can surely connect here: [Github](https://github.com/engyasin) | [LinkedIn](https://www.linkedin.com/in/engyasinyousif/?originalSubdomain=de) | [X](https://x.com/YasinYousif001)


----------

**Table of Contents**

----------

[TOC]

----------


# Part One: Reinforcement Learning

## Introduction

Three months have passed since my last post. In this period, I tried to cover as much as I can about the topics and concepts of MBRL, reading and summarizing more than 10 books and papers, including the very good chapters on Murphy [1] and Sutton [2] on the topic. It is clear to me that MBRL is a huge and loose field, which is an indicator of an immature under-construction field. However, what has been built so far in it is still fascinating, starting from path planning graph-based methods and analytical controllers of physical systems to Monte Carlo Tree Search (MCTS) that has beaten human Master GO Players, through which the concepts and definitions of MBRL were re-examined and shaped gradually, allowing many other studies and experiments for applications in new fields, such as robotics or urban traffic. Now the hard part of it: drawing the full big picture that is both accurate and detailed, and filling the gap in the online guides for this interesting yet often overlooked field.

The kind of problems that RL solves is characterized by its interactive nature and the rarity or the lack of ground truth data. However, what people have been doing mostly in RL is utilizing a safe contained environment in order to try a huge number of possible policies, reaching eventually an optimal model. This has the advantage of avoiding the cost or risk of testing in the real deployment environment.

However, a main cost in terms of accuracy has to be paid here in return, namely, the approximation errors of replacing the real environment with a simulated one.

## Main Branches of MBRL

This process of training the model in simulation, then using the trained model in reality is known also as **background planning**. It is state-independent and learns optimally to react in any given state of the state space.

The other branch of model-based RL is **online or decision time planning**, where the model *searches* in real time for the best possible actions, by doing many different runs in the simulator. The advantage here for the model is seeing the consequences of its actions in the long run or for the full time horizon into the future, ultimately maximizing its final payoff. Additionally, the learned value or policy models here will be specific for that special state. The disadvantage, as you may have guessed, is the need for fast computational performance in order to search fast in real time.

This last formulation of planning sounds very similar to what humans do when faced with some interactive situation: they *imagine* in real time what can be the outcome of taking different types of actions. This imagination process requires a simulated world model in the human brain to predict the long-term response of any given action.

Practically, in decision-time planning methods the training is always started from the current real-world state, and so the trained policy $\pi_{s_0}$ and value $V_{s_0}$ models will be valid only for the current state $s_0$. Therefore, many methods retrain these models from scratch at each new step, so they are common where real-time performance is not an issue. Mixing background and decision time planning methods is also possible in the literature (as in Alpha Go methods).

Under these two categories of planning, all the model-based RL methods can be viewed. Of course, there are methods that combine or mix between these two variants, or even with model-free RL (by learning from the real world as well), and this has in fact led to a plethora of methods for different problems in the literature [3]. But we can clearly see that Model-based RL is the most general formulation of interactive learning, where trying to learn the world model beside the policy model expands the formulation of the sequential decision making problems, leveraging more efficient learning approaches for faster and more accurate learning than to directly interact with the real world model as in model-free RL.

Additionally, we can categorize MBRL methods according to their used World model, namely either learned (from data) or designed (by calibration). Figure 1 below illustrates these categorizations with examples.

<center>
<br>
<img width="100%" src='/images/mbrl/diagrammbrl.svg'>
<br>
Figure 1: The two categorizations of Model-Based Reinforcement Learning. By the moment of planning — online planning (exploring multiple paths in simulation: MCTS, A*, Model Predictive Control) versus background planning (learning a policy from simulated trajectories: self-play board games) — and by the origin of the world model — learned (Dyna, Mu Zero) versus designed (LQR, Alpha Zero). Model-free RL, which learns the policy from deployment-time (real) trajectories, is shown for contrast.
</center>

Note that these two axes are independent: the time of planning and the origin of the world model can be combined freely, and a third axis — the *form* the model takes — is the subject of the next section.

From this brief overview, we can note that MBRL is not just another branch of RL, it is actually the more unifying frame where the form of the world model is part of the definition.

> Note: What distinguishes model-free Reinforcement Learning is that the training environment is the same as the deployment environment, where we can afford to interact (sometimes randomly) many times within it.

**Think about it:** In Chess or GO (another board game), we have a huge state space. You can try to use a simulated chess board with all the rules encoded (world model), and train model-free RL models with DQN or PPO, and you may be able to generate very good players. However, esp. in harder games like GO, utilizing planning (both background and online) has shown much better results. The reason for that is the huge state space where model-free RL alone will still struggle to learn and explore intelligently. What MBRL methods like MCTS or Alpha-Go offer is **smart search**, which makes it easier for the RL to learn and also more efficient to search by RL guidance. In that regard, the MBRL is learning the game value model, or sometimes the actual game model as in **Mu Zero**.

## The World Model in MBRL

The importance of a world model (or environment model) is enabling the possibility of long-term planning by testing many possible trajectories beforehand (based on the actual current and past states) without the risk of taking unexplored actions in reality.

Real Examples utilizing MBRL:

- Opponent modeling in traffic situations (for self-driving cars)
- Mastering the game of GO (a board game with huge action space)
- Controlling robotic arms by training on a learned model

Advantages of MBRL:

- Fewer interactions with the real world are needed (than model-free RL)
- Adapting to changing rewards and dynamics

The world model in MBRL contains mainly:

$$
\begin{gathered}
\text{Transition \& Reward functions} \cr
\left[ \quad
\begin{aligned}
s_{t+1} &= f_s(s_t,a_t): S \times A \rightarrow S \cr
r_{t+1} &= f_r(s_t,a_t,s_{t+1}):  S \times A \times S \rightarrow \mathbb{R}
\end{aligned}
\right.
\end{gathered}
$$

But can also include:

$$
\left[ \quad
\begin{aligned}
a_t &= f_s^{\ast}(s_t,s_{t+1}) \quad \rightarrow \quad \text{(a reverse model: inferring action from transition)} \cr
d_{ij} &= f_a(s_i,s_j) \quad \rightarrow \quad \text{(a distance function: cost between two states)} \cr
G_t &= Q_{\pi}(s_t,a_t) \quad \rightarrow \quad \text{(a return function: payoff value for entire game)}
\end{aligned}
\right.
$$

All these functions represent the result of learning the actual world model, which will be used later for *simulating and imagining* the play for a given agent policy. They can be either **parametric** (as in Neural networks or hand-designed physical models) or **non-parametric** such as Gaussian Mixture models or Decision Trees, as summarized in Figure 2.

<center>
<br>
<img width="100%" src='/images/mbrl/modelstypes.svg'>
<br>
Figure 2: Types of world models used in MBRL. Parametric models (e.g. a hand-designed physical model such as the bicycle model, or a neural network) carry a fixed set of parameters, while non-parametric models (e.g. Gaussian Mixture Models or Decision Trees) grow their structure with the data.
</center>

Lastly, it is worth mentioning that some parametric world models are learned in a latent space instead of the actual state space, esp. when the space contains 2D image data. So the transition and reward models depend on a latent variable $l_t = Encoder(s_t)$ instead of the state. A famous example of that is **Mu Zero**, as we will see below.

## The Price of a Learned Model

Everything above assumes the world model is worth planning in. It usually is not, for very long. A learned transition function is fitted on *one-step* errors, but planning uses it in a loop, feeding its own output back in as its next input. Whatever error the model makes at step one becomes part of the input at step two, and the states the rollout visits drift steadily away from anything in the training data. Model error therefore **compounds with the planning horizon**.

Worse, the planner is not a neutral consumer of the model. It actively searches for the highest-return trajectory it can find, and the highest-return trajectory is very often one that exploits a place where the model is *wrong* — a region the data never covered, where the model happily promises a reward the real environment will not pay. A stronger optimizer makes this worse, not better.

That single fact explains most of the design decisions in modern MBRL:

- **Keep the rollouts short.** Rather than imagining whole episodes, branch a handful of steps off states the agent has actually visited, so the model is only ever asked to extrapolate a little.
- **Model the uncertainty, not just the mean.** Train an ensemble of dynamics models (or a probabilistic one) and let the disagreement between them stand in for "we do not know it here", then plan against that spread instead of against a single confident prediction.
- **Replan at every step.** Compute a whole plan, execute only its first action, throw the rest away and replan from the new real state. This is exactly what Model Predictive Control does, and it is a large part of why decision-time planning is more robust than trusting one long rollout.

Figure 3 sketches the situation.

<center>
<br>
<img width="100%" src='/images/mbrl/modelerror.png'>
<br>
Figure 3: Model error compounds with the planning horizon. The model and the real environment agree near $s_0$, so a short rollout is informative; a few steps later the predicted trajectory has drifted far enough that the planner is optimising a trajectory the real environment will never produce. The shaded band is the disagreement across an ensemble of models, which is the usual stand-in for "the model does not know here". Generated with AI by author.
</center>

## MBRL Main Methods

In the following we will go over the main types of models that are seen as MBRL in the literature. The math formulations and implementation notes will be discussed as well. All these methods can be seen in the figures above (the cover image and the branches in Figure 1), as they represent different combinations and ordering of Online and Background Planning, or of Planning and Model-free Learning. The order of listing the methods follows generally the historical timeline of their proposal date, with two groups kept together rather than split by date: the MCTS methods for learning board games, which it is fitting to view in sequence, and the continuous-control methods at the end, which share a problem setting rather than a decade.

### Dynamic Programming

As we saw in the [previous post (on RL)](https://medium.com/gitconnected/the-reinforcement-learning-algorithmic-landscape-577ade2cc485), the main relation that allows learning in DQN is called the "Bellman Equation". In this equation, the relationship between the reward value of the current $(s,a)$: state-action pair and the future estimated optimal value of the next state $V(s_{t+1})$ from one side, and the optimal value of that pair of $(s,a)$ from the other, is established. In dynamic programming, we sweep the entire state space (represented by a tree) multiple times, then use the estimated returns to infer the state-action value (also called Q-function) which helps choosing the best action in any state in the game/system.

Inferring the $Q$ function in this way is called **value-iteration** methods. However, there is another way to use these sweeps, namely with the **policy-iteration** methods.

So Dynamic Programming can be seen as a *full search* algorithm too, but for learning the optimal value function (it is worth noting that Bellman and policy-iteration equations are conditioned on a given policy, and should be true for the optimal one, so applying them iteratively should let the policy model approximate that optimal model.)

Therefore, it is an essential part of model-based reinforcement learning, as estimating the value functions is part of learning both the policy as well as the world model. It is also the strictest model-based method of all: a DP sweep needs the transition and reward functions in closed form, since it averages over *every* successor state rather than sampling one. Every method that follows is, in one way or another, a way of relaxing that requirement.

### DYNA: Integrated Planning, Acting, and Learning

Dyna is the algorithm proposed by Sutton in his RL book [2]; the name goes back to his 1990 architecture for approximating **dyna**mic programming, and the learning here is indeed dynamic for both the environment and the policy models. Basically, as Figure 4 shows, where it is broken into ordered steps in Figure 5 too, it follows all the arrow operations:

- It trains $\pi$ both from real and simulated trajectories (that's why it is actually considered a mixed approach of model-free and model-based learning).
- It trains both a world model and a policy model in parallel and iteratively

The general framework for Dyna follows the following logic:

- The agent starts by interacting with the real environment to give experiences using its current policy $\pi$ or value $V(s)$ models.
- These experiences are utilized to train all of the world, policy and value models, for example using DQN algorithms (this is called **Direct RL**).
- Lastly the agent interacts with the learned world model, and updates its policy from the resulting rollouts (this is called **Indirect RL**).

In Sutton's book, Dyna trains the agent first on real trajectories, namely updating its Q-model (in that case it is called Dyna-Q):

$$Q_{new} \leftarrow Q_{old} + \alpha \left[R + \gamma \max_{a'} Q(s',a')-Q_{old}\right]$$

Then for multiple times using the "imagined" rollouts, which is basically the planning phase. The learned model in that formulation was purely a buffer of the past recorded trajectories, but of course a learned parametric model can be used instead, as in the Mu Zero paper [4].

This alternating between the two modes of training reduces the needed number of interactions with the real world. Finally, we note from this that Dyna is a hybrid model-free and model-based method, where it uses background planning (not at decision time) for its model-based learning part.

#### Dyna-Q+

If the environment is changing with time, then Dyna-Q would suffer from slow adaptation to these changes; that's why Dyna-Q+ was proposed: by adding an additional reward term to encourage visiting the under-explored states. In this manner, the models will learn the changes faster, as they keep checking on old states that may have changed.

#### Prioritized Sweeping

In this variant, the Q-model updating rule samples selectively by prioritizing the transition tuples $(s,a,s',r)$ of the highest possible change for the value of $Q$, namely:

$$ \left| R + \gamma \max_{a'} Q(s',a')-Q_{old} \right| $$

The queue is then worked backwards: whenever a state's value changes appreciably, it is its *predecessors* that get pushed onto it — that backward sweep is what the name refers to. In this way, the updates for $Q$ will be more informative and lead to faster learning.

<center>
<br>
<img width="100%" src='/images/mbrl/flowmbrl.svg'>
<br>
Figure 4: The full MBRL (Dyna) loop. Acting (online) produces real trajectories from the real world environment; those trajectories both train the agent's policy and value models directly (Direct Learning) and update the learned world environment. Planning (offline) then generates simulated trajectories from that learned model, which train the same policy and value models indirectly (Indirect Learning). The agent holds a Policy and a Value head tied together by the Bellman Equation.
</center>

<center>
<br>
<img width="100%" src='/images/mbrl/oderedflowmbrl.svg'>
<br>
Figure 5: The same loop unrolled into its ordered steps. (1) Background planning: interacting for several episodes in simulation and learning the policy and value models from those interactions, exactly as in model-free RL. (2) Acting for one step: $a_n = \pi(s_n)$ is applied to the real environment, which returns $s_{n+1}$. (3) Online planning from the current state: multiple paths are tested in the learned model (as in Monte Carlo Search or Model Predictive Control) and the first action of the highest-payoff trajectory is returned — the trained policy alone can be used, but in practice online planning gives better actions. (3-1) Updating the world model: the collected real trajectories $(s, s', a, r)$ are optionally used to refine the learned world environment.
</center>

### MCTS

Monte Carlo Tree Search is a strong search algorithm (the algorithm and the term are due to Coulom in 2006 [5], while the UCB-based selection rule shown below — UCT — was introduced by Kocsis & Szepesvári in the same year [6]) that was able to outperform pure supervised learning or reinforcement learning models for board games, most notably GO. It was also used in other domains like Planning, Control and Scheduling. Its main points of strength can be summarized as follows:

- **Balanced exploration and exploitation:** for many states, which helps finding edgy policies, hard to find with other learning or searching methods
- **Rollout-based estimation** of state values: By playing the game to the end with a random policy for a large number of times starting from a given state, the **win-rate** gives an accurate estimation (following the law of large numbers) of the expected return for that state under that random rollout policy — not under optimal play. This process is known as **Monte Carlo Simulation**.

As the name suggests, MCTS represents the game as a tree where nodes are the states and edges are the state-action pairs. Basically in MCTS we have two stages for searching: first the **selection stage**, where we use a selection policy (usually the *Upper Confidence Bounds Policy* — shown in Figure 6) which is run on the known part of the game tree. Second is the **simulation stage**, where we use a random policy starting from a leaf node (of the known part of the tree) to run many rollouts, estimating in the process the expected return for that node and all of its direct children, as well as updating the expected return for all the parent nodes on the previous path. At the end we add the children nodes to the known part of the tree, as shown in Figures 6 and 7. We note here that the more depth we have for the known part of the tree, the more accurate the estimation of the $Q$ or $V$ values for the nodes will get. Additionally, as you may have guessed it, following the edges of the highest value in the tree represents the most updated version of the policy.

MCTS is considered an on-going (or anytime) learning strategy, where we can learn either at training time or at decision time (both background and decision time planning). It also requires the game model, so it is a model-based method. However, you may still have some questions; below we will mention the rest of the unclarified points, to complete the picture:

**Q: If I'm training a model as a chess-player, I would need an opponent model in order to advance the game. What kind of model is that in MCTS?**

**A: Certainly. In some works, like Alpha-Go, a self-play methodology is used, where the MCTS plays against itself, so it runs the two players sequentially using the same tree selection policy for the selection stage and random policies for the random part.**

**Q: Is MCTS used for background planning or online planning (during a real game)? Or both?**

**A: By running MCTS from scratch on the standard initial position of the chess game (for example), you get a tree that can play any game, but weak with advanced steps, where the tree sub-branches get very large. By running MCTS for every given state of the game, based on the opponent responses, you get a focused search on that state, but will need some time to "think" in the move**

**Q: When should I stop searching with MCTS?**

**A: As it is an on-going (anytime) search method, you can run it indefinitely, so you should stop at the latest possible time point you could, to maximize the searched space**

**Q: After reaching a leaf node, following the selection policy, how do we choose the best action in a real game? We would need to explore all the children nodes.**

**A: Yes, we expand by exploring all the children nodes, possibly in parallel, making them the new leaf-nodes. Also note that the number of random plays from each node is also adjustable based on the time and computational resources we have**

<center>
<br>
<img width="100%" src='/images/mbrl/MCTSRaw.svg'>
<br>
Figure 6: The four stages of a single MCTS simulation round — Selection, Expanding, Simulation and Backup — shown on the game tree, together with the Upper Confidence Bounds (UCB) selection policy. Every node stores the number of visits $N$, the number of wins $W$ and the expected return $V = W/N$, all initialized to 0. $C$ is a constant (in some papers it is $\sqrt{2}$, for the case where $Q$ is within [0, 1]).
</center>

> The four steps of MCTS are part of a "simulation" round. Note that every simulation will contain many random plays to set the value for one leaf node; although technically these plays are also simulations.
>
> We see in the UCB relation in Figure 6 that the visit count for the children nodes $N_i$ is the divider, so the less visits a child node gets (with respect to the parent node visit count), the more likely it will be selected for exploration. This value balances the exploration-exploitation feature of MCTS.

<center>
<br>
<img width="100%" src='/images/mbrl/gif/mctsraw.gif'>
<br>
Figure 7: An animated walkthrough of one MCTS round on a Tic-Tac-Toe game tree. Starting from the root node with all visit counts $N$ and values $Q$ (or the won-games ratio) initialized to 0, the animation cycles through Selection, Expansion (expanding to all children nodes in parallel or at random and adding them to the explored set), Monte Carlo Simulation (random play many times, recording win/lose) and Backpropagation (updating $N$ and $Q$ for all nodes along the path).
</center>

> Some works modify MCTS to save the value of $Q$ for each node not only on the explored path of the tree, but also on the randomly simulated path

### GO Game Policies

After pure MCTS showed its effectiveness in board games like GO [5], [6] in 2006, reaching advanced levels, the new challenge became mastering the game of GO even further by beating the human world master. GO is a board game with white and black stones, where the two players compete to hold and encircle the largest amount of areas on the board by placing the stones on the intersections (Figure 8). Each stone has a degree of freedom represented by the number of free intersections around it. If it has 0 degrees of freedom, then it becomes "captured" and should be removed. This also applies to a group of stones. The score is calculated by the number of stones and the degree of freedom for groups, which is called "area scoring".

<center>
<br>
<img width="100%" src='/images/mbrl/goboard.jpg'>
<br>
Figure 8: A GO board in mid-game. The stones sit on the intersections of the grid rather than inside the squares; the free intersections directly adjacent to a stone (or to a connected group of stones) are its degrees of freedom, and a stone or group left with 0 of them is captured and removed from the board. Photo by Elena Popova on Unsplash.
</center>

This challenge has led to a series of advancements in the field (Figure 9), all of them based on MCTS and RL. Below, we will review this series of works, and how they improve on the previous models, namely, we start with:

- Alpha GO [7]: the first model to beat expert human GO players. It needs a dataset of human recorded plays to learn from initially.
- Alpha GO Zero [8]: The appended zero in the name is related to learning from 0 human datasets, only self-play and searching in simulated games
- Alpha Zero [9]: This is a generalization of Alpha GO Zero, where multiple board games, like Chess, GO, and Shogi were learned
- Mu Zero [4]: This is the most advanced version in this series (that we will review). What is most interesting in this model is its ability to learn the policy as well as a model of the game's dynamics that is good enough to plan with (not the literal rules). Namely the transition and reward models are learned jointly with the policy and value models.

<center>
<br>
<img width="100%" src='/images/mbrl/goModelsUpdated.svg'>
<br>
Figure 9: The Alpha Go family of models and what each one adds. Alpha Go needs human-plays datasets; Alpha Go Zero learns from self-play only; Alpha Zero plays different games; Mu Zero learns the game dynamics itself. All of these models are based on combining MCTS with Reinforcement Learning.
</center>

We start below with Alpha GO.

#### Alpha GO

This is the first work in the series [7] that combines the search of MCTS with Reinforcement Learning, learning both the policy model and the value model. In 2015 it was able to defeat a professional human player in the game of GO.

The most important remarks regarding this method are as follows:

- It needs human recorded plays to warm-start the RL policy model (by using supervised learning on these trajectories), as it shows that learning RL policies with rewards only limits the exploration ability of the learned policies. Additionally it uses the supervised learning model to replace the random play stage in MCTS (where the model plays against itself many times to estimate an average return from a given state). *The paper actually uses a lightweight version of the model here as it needs to run fast*

- The selection policy in MCTS is modified to include the RL policy, namely as follows:

$$ a_t = \arg\max_{a} \left[ Q(s_t,a)  + C \ \mathcal{P}_{\pi}(s)\big|_a  \ \frac{\sqrt{\sum_b N(s,b)}}{1+N(s,a)}\right] $$

Where $b$ is the children nodes, $\mathcal{P}_{\pi}(s)|_a$ is the prior based on the RL policy, and $C$ is a constant (in the paper it is set to 5).

In this case, the prior will be updated between the MCTS simulations, so it will also be recorded for every node, exactly like the value and the visit count.

- The RL policy model $\pi$ is trained through self-play, namely using policy gradient methods (like REINFORCE or PPO).

- As for the value model $V(s)$, estimating the expected return (win-rate), it is trained by regression on the final score of each self-play game. Inside the search, however, a leaf node is not evaluated by the value model alone: its value is blended linearly, with a factor $\lambda$, with the outcome of a fast random rollout from that leaf:

$$V(s_t) = (1-\lambda) v_{\theta}(s_t) + \lambda Z_t$$

where $Z_t$ is the win/lose score of that rollout (usually 1, -1, or 0 for a tie in some games), $v_{\theta}$ is the value model, and $V(s_t)$ is the leaf evaluation that MCTS actually backs up. $\lambda$ trades off how far the search trusts the network against how far it trusts the rollout.

#### Alpha GO Zero

In this update [8], the supervised learning policy model from human data is dropped. That happens as self-play is also used to train the policy model of the reinforcement learning model, but by **producing its label directly from MCTS-calculated Q-Values** as Figure 10 shows. In that regard, MCTS is categorized as a "Policy improvement operator" and the policy model is learning from scratch.

The value model is updated based on each self-play, where it corresponds directly to the probability of winning given the current state, as follows:

$$V_{\pi}(s) = \mathbb{E}_{\pi} [Z \mid s] $$

In that regard, MCTS is categorized as a "Value Estimator enhancer".

> In case that was not clear: **After each loop in MCTS (also called a simulation), the policy model $\pi(s)$ will be trained on the Q-vector from MCTS as a label with cross-entropy loss, and the value model will take the final result score $Z$ as a label with a similar binary classification loss function. Both steps are done for all states across the rolled-out path**

Lastly the joint loss for both models will be as shown in Figure 10.

<center>
<br>
<img width="100%" src='/images/mbrl/alphago0.svg'>
<br>
Figure 10: How Alpha Go Zero turns MCTS into training labels. Self-play with MCTS produces a visit count per action at the root; those counts, sharpened by a temperature parameter, form the training label for the policy head, while the final game score serves as the label for the value head. Both are combined into one joint loss over all states on the rolled-out path, and both heads share a common base part of the network.
</center>

In this method there are two parts to the workflow:

- Offline training through self-play
- Online playing by utilizing both the trained policy model within the enhanced MCTS search in real time.

> Worth noting also regarding the structure of the network, that both the policy and value models share a base part, which was CNN layers for processing the grid of the GO or the chess board.

#### Alpha Zero

In this paper [9], the last model of Alpha Go Zero is generalized for learning multiple board games.

As the work in [10] (lessons learned from Alpha Zero) shows, the online deployment of the trained model is done within the MCTS search algorithm, namely in 3 steps:

- Full scan of the following possible steps for T1 timesteps within the tree. This should follow all the possibilities of taking every action in every step.
- Rollout utilizing the trained policy model, starting from all the branches found in the previous step, for T2 timesteps. This should give a possible imagined play given the set of possible states.
- Evaluating the resulting states from the previous step using the trained value function to estimate the winning probability.

Then by taking the very first action associated with the highest value, we maximize the probability of winning the actual game. Figure 11 below illustrates this idea.

This online deployment, though it needs more time for computation, shows to be better in practice than using the trained policy alone.

> This three-step reading is Bertsekas' abstraction of the search — full lookahead, truncated rollout, terminal cost approximation — which is exactly the structure of Model Predictive Control, and the bridge to part two. Alpha Zero itself runs its PUCT-guided MCTS at play time.

<center>
<br>
<img width="100%" src='/images/mbrl/alpha0Deploy.svg'>
<br>
Figure 11: Online deployment of a trained Alpha Zero model. From the current state $s_t$, a full search enumerates the immediate actions, the trained policy rolls each branch forward, and the trained value model estimates $V(s_x)$ for the resulting states. The first action on the highest-valued branch is the chosen action.
</center>

#### Mu Zero

In Mu Zero [4], the game rules aren't provided, and the model should learn by itself how to play (and win) based on the sole environment interactions (parametric world model). This is done in Mu Zero in a learned world model $g()$ taking a vector from a latent state space $S_{hk}$ (where an encoder transforms the current and previous state into a latent vector; in the paper they used observations instead of states, following the more general Partially Observable MDP), with the current action, and giving the next latent vector as well as a reward value.

Both the policy and value models are learned in the same way as Alpha Zero, but by utilizing the latent state space.

All of the four models — the encoder, the world model, the policy and the value model — are learned jointly with one sum of loss values to be back-propagated through all the networks, utilizing the rollouts in the real games sampled from a replay buffer.

To clarify this explanation, we start by defining the terminology (as in the Mu Zero paper):

- $S_{hk} = h(o_{i:k})$: an encoder taking the recent history of observation vectors and transforming it to latent space.
- $g(S_{hk},a_k) \rightarrow (S_{hk+1},r_{hk+1})$: a world dynamic model, predicting both the next latent vector, along with the reward for taking the action $a_k$
- $f(S_{hk}) \rightarrow (P_k',v_k')$: a prediction model containing both the policy and value models.

The workflow for the simulation phase (before training, only to collect real rollouts):

- All the models' weights are initialized randomly
- Then in a loop: the current history of observations (in the real game) is passed to the encoding function $S_{hk} = h(o_{i:k})$.
- Then starting from the latent state $S_{hk}$, MCTS is applied utilizing the learned dynamic model $g(S_{hk},a_k)$. At the end, an action $a_k$ will be sampled based on the MCTS simulation round (based on the visit count).
- The sampled action will be performed in the real game, while saving the transition to the next state, the reward, and the visit count from the MCTS in a replay buffer.
- The last three steps will be repeated for the full episode until the game is finished, and the outcome will be saved in the buffer as well.

This simulation phase will result in a replay buffer containing real trajectories generated by the models of Mu Zero.

In the training phase:

- A trajectory is sampled from the buffer
- Recursively (from the last state), all the four models will be updated; while the labels for the policy and value models are exactly as in Alpha Zero, the dynamic world model is trained only through its reward prediction against the real rewards. There is deliberately no loss on the latent vector itself: the latent space is left unconstrained and only has to be good enough to predict reward, value and policy, which is why Mu Zero never needs to reconstruct observations.

> The ability to learn its own model of the dynamics allows Mu Zero to learn any game: board games, Atari games, or other games not tested in the paper.

### Learning the Dynamics Directly

Everything so far learned a model in the service of a search over a discrete game tree. A parallel line of work asks the same question for **continuous control** — a robot arm, a cart-pole, a walking body — where there is no tree to search and the state is a vector of real numbers. Three methods span most of that space, and each answers the model-error problem of the previous section differently.

**PILCO** [11] (2011) takes the non-parametric route from Figure 2. It fits a Gaussian Process to the transition function, which gives it not merely a prediction but a calibrated variance at every state, and then propagates that uncertainty analytically through a multi-step rollout to obtain a distribution over the return. Because it optimizes the policy parameters against that distribution rather than against one trajectory, it never over-trusts a region it has not visited, and it remains among the most data-efficient methods ever published — minutes of real interaction rather than days. The price is scale: Gaussian Processes do not cope with high-dimensional states or large datasets.

**PETS** [12] (2018) keeps the uncertainty and swaps the model. It trains an **ensemble** of probabilistic neural networks, reads the disagreement between them as the model's own ignorance, and plans at decision time: at each step it samples candidate action sequences, scores them across the ensemble, keeps the best ones (the Cross-Entropy Method), executes only the first action and replans. That is Model Predictive Control with a learned model — all three mitigations from the previous section applied at once.

**World Models** [13] (2018) and the **Dreamer** family [14] that grew out of it return to background planning, but move the whole problem into a latent space. An encoder compresses pixels into a small latent vector, a recurrent model learns the dynamics *in that latent space*, and the policy is then trained entirely inside the model — the agent improves without touching the real environment at all during the update. The kinship with Mu Zero is partial: all of them learn dynamics in a latent space, but where Mu Zero deliberately leaves that space unconstrained, World Models and Dreamer shape it by reconstructing the observation, which gives a richer training signal at the cost of modelling detail the policy may never need. The other difference is what the latent model is handed to — Mu Zero gives it to MCTS at decision time, Dreamer gives it to an actor-critic that trains in imagination.

## Wrapping Up Part One

Stepping back, every method in this part is an answer to two questions: **where does the world model come from**, and **when do you plan with it**. Figure 12 places them all on those two axes.

<center>
<br>
<img width="100%" src='/images/mbrl/methodsmap.png'>
<br>
Figure 12: The methods of part one on the two axes of Figure 1 — where the world model comes from, and when the planning happens. Alpha Go and Mu Zero straddle the horizontal axis because they train in the background and still search at decision time. The dashed entries are the designed-model methods that part two takes up. Generated with AI by author.
</center>

Two things stand out. The learned-model, decision-time corner is thin, and that is not an accident: planning at decision time inside a model you also had to learn is the hardest combination in the field, because search pressure and model error work against each other exactly as described above. And the strongest systems here, Alpha Zero and Mu Zero, decline to pick a side on the second axis at all — they train a policy in the background and *still* search at decision time, because the search repairs what the trained policy alone gets wrong.

The left half of that map is where part two goes. A\*, LQR and Model Predictive Control all plan in a model that was designed rather than learned, and they come from optimal control rather than reinforcement learning - a field that has been solving this same problem, with different words for the same objects, for considerably longer. We will connect the two vocabularies, and close with a path-planning example that puts MPC, A\* and RL together.


# Part Two: Optimal Control

## Optimal Control Formulation

Reinforcement Learning, which has its roots in Dynamic Programming, is about finding the optimal control policy of specific dynamical systems. However, these systems were also studied and controlled using a different set of analytical methods, that tried to find a closed-form solution, rather than learning a policy, namely in an older field called: **Optimal control**.

So in that regard, the policy is found without learning, but by modeling the system under study. These approaches worked for contained systems, like the mass-spring-damper system, or balancing items on a surface, where the parameters can be clearly estimated. However, these methods cannot address systems like board games, or multi-player video games, where the system behavior cannot be written as simple equations.

Here we start by introducing the terminology used in this field (and you can easily note the equivalent symbols used in RL), and in a later section we will introduce one of its most famous methods, LQR (Linear Quadratic Regulator).

Given the system below:

$$
x_{k+1} = f(x_k,\mu_k,\omega_k): \  k=0,1,\dots,n$$

governing how the next state $x_{k+1}$ results from the current one $x_k$, as an element from the state space $X$. $\mu_k$ is the control vector belonging to the control space $U$ (in RL this is the action space). Lastly, $\omega_k$ is random noise in the system from the noise space $\Omega$. The optimal control target is to get a formula for the policy vectors

$$ \pi = \lbrace \mu_0 , \mu_1, \dots, \mu_n \rbrace$$

which minimizes the total cost over an infinite time horizon, given as:

$$J_{\pi}(x_0) = \lim_{N\to \infty} \mathbb{E} \left[ \sum_{k=0}^{N-1} \alpha^k g(x_k, \mu_k(x_k), \omega_k ) \right]$$

where $g$ is the cost of one step (the negative of the reward in RL) and $\alpha$ is the discount factor. This total trajectory cost can be decomposed, similar to the Bellman equation, as the cost of the current step, and the estimated cost for the rest of the trajectory. We will add the minimization requirement to the formula as well, which gives the optimal cost:

$$J^{\ast}(x_{k}) = \min_{\mu_k \in U} \mathbb{E} \left[ g(x_k, \mu_k, \omega_k ) + \alpha J^{\ast}(f(x_k, \mu_k, \omega_k )) \right]$$

To connect the two vocabularies, the table below lists the equivalent terms:

| Reinforcement Learning | Optimal Control |
|---|---|
| state $s$ | state $x$ |
| action $a$ | control $\mu$ |
| reward $r$ (maximized) | cost $g$ (minimized) |
| value $V(s)$ | cost-to-go $J(x)$ |
| discount factor $\gamma$ | discount factor $\alpha$ |
| world model (transition function) $f_s$ | system equation $f$ |

Note also that we used the system formula $f()$ above. We will return to this formula again when extracting the equation of LQR later.


## MPC (Model Predictive Control)

This methodology is considered Model-based reinforcement learning because it utilizes a world model to test multiple different possible trajectories up to a certain length in the future, calculating the return (as accumulated reward) on these paths. Based on these simulation results, it recommends taking the first action of the trajectory of the highest return, for the agent in the real world, as Figure 13 shows. From this explanation, we can see here three variables that lead to many different variants of MPC:

- The length of the simulated trajectories: this should be long enough to experience the consequences of any given action. But longer simulations will of course slow down the algorithm.

- The number of tested trajectories: too few will ignore promising actions and too many will be slow.

- The policy for testing itself: MPC in that regard will be enhancing over an existing policy (including a random policy: in which case it will be called *random shooting*), by testing that policy in that exact situation (locally optimal) and for multiple time steps in the future, with some randomization (to allow multiple possibilities).

Two points worth noting here:

- We can be running a good global policy and still use MPC to improve it further for the exact states we're applying it to.

- MPC is utilized mostly in real time for control programs based on an existing world model (at decision time), and commonly used with deterministic environments allowing for long-term trajectory forecasting.

<center>
<br>
<img width="100%" src='/images/mbrl/mpc.svg'>
<br>
Figure 13: How MPC methods work for every time step: the agent tests multiple action sequences in the simulated model (imagination), then applies only the first action of the sequence with the highest return in the real world.
</center>


## LQR: Linear Quadratic Regulator

Based on the optimal control formulation above of the dynamical systems, one of the most popular solutions (LQR) is derived based on the linearity assumption of the system. Namely, we can rewrite the system equations in matrix formulas as follows (leaving the noise out for simplicity):

$$ 
x_{k+1} = A x_k + B \mu_k $$ 

Which is the linear part of the name. Furthermore, the cost at any step is assumed to be quadratic, as follows:

$$
g(x,\mu) = x^T Q x + \mu^T R \mu$$

Based on the final formulation of the accumulated cost (negative return):

$$J^{\ast}(x_k) = \min_{\mu_k \in U} \mathbb{E} \left[ g(x_k, \mu_k, \omega_k ) + \alpha J^{\ast}(f(x_k, \mu_k, \omega_k )) \right]$$

We can rewrite it as follows:

$$J^{\ast}(x_k) = \min_{\mu_k \in U} \left[ x_k^T Q x_k + \mu_k^T R \mu_k + \alpha J^{\ast}(A x_k + B \mu_k) \right]$$

The last formulation can lead us to the following formula:

$$ J(x) = x^T K x $$

Where $K$ is a positive symmetric matrix. This relation is also true (with a corresponding $K^{\ast}$ matrix) in the case of the optimal policy and optimal cost.

To find $K^{\ast}$ it is proven that we should solve the Riccati Equation [10], given here without discounting ($\alpha = 1$):

$$
\begin{aligned}
K &= F(K) \cr
F(K) &= A^T(K-KB(B^TKB+R)^{-1}B^TK)A + Q
\end{aligned}
$$

After we find $K^{\ast}$, this is good news, as we now have a formula for the optimal return, and since we also assumed that the world model is linear, the optimal policy is linear too:

$$\mu^{\ast}(x) = L x$$

Where it is also proved that this matrix ($L$) will be given in terms of $K^{\ast}$ as well:

$$ L = - (B^TK^{\ast}B+R)^{-1}B^TK^{\ast}A$$

Which gives us our optimal policy.


### Non-linear Systems

LQR above solves the issue but only for linear systems, which is not always the case.

To address non-linear systems, we can use a small trick, namely approximating to a linear system (locally) then applying the LQR policy there.

So in case we have the nonlinear system:

$$
 x_{k+1} = f(x_k, \mu_k) $$ 

we can take the derivative at the current time point:

$$ \partial x_{k+1} = \frac{ \partial  f}{\partial x_{k}} \partial x_{k} + \frac{\partial  f}{\partial \mu_{k}}  \partial \mu_{k}$$

Therefore we have an approximation of the matrices: $A = \frac{ \partial  f}{\partial x_{k}}$ and $B = \frac{\partial  f}{\partial \mu_{k}}$ to find $K^{\ast}$ and $L$.


## PID: Proportional - Integral - Derivative Controller

In some cases where it is hard to model the system parameters, and we have to perform real-time control, we can apply simple methods known as feedback control. For example, controlling an air conditioner to reach an optimal value in a room (where many factors influence how much we should heat the air), or controlling robot wheels to move a given distance.

How does that compare to Reinforcement Learning?

- Here we don't have an environment model, so we can exclude learning by simulation
- We can theoretically use model-free RL learned from rollouts, however, we are mostly controlling here one variable (like rotation speed, or heating intensity), so a simple formula with calibrated parameters will do fine. For instance the Proportional - Integral - Derivative Controller **(PID)**

The idea for PID is simple: we measure the current tracked value $y(t)$ at time point $t$ (in real time under operation), then we subtract it from the desired value $y'(t)$ to get the error signal $e(t) = y'(t) - y(t)$. Based on that signal, we adjust the control signal $u(t)$ following a generic relationship, that contains a direct proportional term of that error, as well as an integral and a derivative term, each multiplied by an experimentally set parameter. This last part is very important, as PID will require thorough testing and calibration to find the optimal values for every case.

$$ u(t) = A e(t) + B \int e(t) dt + C \frac{d e(t)}{dt}$$

**Q: Can we use PID to balance a pole on a cart (famously balanced with DQN methods)?**

**A: Yes, there is one parameter to control: the force on the cart**


## Heuristic Search Methods

These are traditional AI methods for decision-time planning. For every state, the agent forms a sub-tree of children nodes (next-step states), and then advances through them until it reaches an edge node (called leaf node), where the sub-tree node values are unknown. Then it has to estimate the value (expected return) of this node and use it to update all the parent nodes sequentially across the navigated path up to the root node.

### A\* (Heuristic Search)

It is a heuristic search method applied as a tree search, and famously used for path planning in robotics. The value in this method is calculated as the negative sum of the distance/cost to the needed node, and the estimated distance/cost from it to the goal node. The task of A\* will then be following the path of the least cost/highest value nodes (Figure 14). This method can guarantee reaching the goal node with the least cost (if possible at all) given that the estimated cost is admissible (meaning it never overestimates the real cost, but it can underestimate it).

The formula of A\* can be written as:

$$ J_{s_0}(s_t) = g(s_0,a) + J_{s_1}(s_t)$$

Which seems similar to the Bellman formula: the cost to reach the target $s_t$ from the initial location $s_0$ is the cost of the current step added to the estimated cost to reach the final destination from there.

This search through the tree will result in a cost or value map, which can be used to get the best action in the initial current state and apply it in the real world, then recalculating this map for the next state (in other words, applying MPC).

<center>
<br>
<img width="100%" src='/images/mbrl/astar.svg'>
<br>
Figure 14: One step of A*: the visited nodes (red), the frontier (blue), and the rule for picking the next frontier node, as the least sum of the cost to come $g(n)$ and the estimated cost to goal $h(n)$.
</center>


# Practical Example: Robot Path Planning

In this section, we will go over the most common and important path planning and navigation methods, looking esp. for useful and efficient formulations of the problem where reinforcement learning can be used to improve the result. The motivation here is that once we gamify the planning problem, we don't need to "plan" an optimal path, instead we can start to "learn" what such a path might look like, as learning has the advantage of being easier to deploy and more flexible than fixed formula algorithms. Some may still see these ideas as debatable, but exploring a learning alternative is definitely an interesting quest worth the effort. What is more important is the correct application or deployment of such alternatives: using it in just any sub-task of the planning problem might not guarantee the full exploitation of its potential.

This is why learning the environment model in addition to the best policy model (the planner) is essential for that comparison. This is especially useful for the case of unknown or uncertain environments as in SLAM problems: the agent interacts with the real environment, a world model is learned from these interactions to create simulations, and the policy model is trained on the real as well as the simulated trajectories.

## Difference between Navigation and Planning

We start our review by differentiating between two important keywords in the field, Navigation and Planning:

- **Planning**: is the problem of finding a path towards a goal utilizing a known map of the area. It is also called motion planning or path planning.
- **Navigation**: unlike planning, it doesn't depend on any representation of the environment map, which makes it simpler. Instead it uses direct surrounding readings from sensors; as an example, reactive navigation methods (Braitenberg Vehicles, Bug 1 and 2) control the speed and steering angle directly based on sensing the goal and obstacle locations.


## Reactive Navigation

These are navigation approaches that depend directly on sensing the obstacles as well as the relative goal location. So it is mainly a formula that takes the locations of the goal and the nearby obstacles to calculate the speed and rotation directly, for example: PID controllers.


### Braitenberg Vehicles

These are special controllers for reactive navigation. We will explain next their most basic formula; more extended formulas can be found in [15], [16].

In this setting, as Figure 15 shows below, two sensors measure the closeness to the goal (from each sensor position): left sensor $S_L$ and right sensor $S_R$. The exact reading for the left one (and similarly for the right) is given by:

$$ S_L = \frac{200}{(x_L-x_{goal})^2+(y_L-y_{goal})^2+200} $$

From these readings, the needed speed is directly:

$$ v = v_{max} - S_L - S_R $$

and the steering angle of the front wheels:

$$ \gamma = K_s (S_R - S_L) $$

where $K_s$ is a constant that can be set experimentally (its sign should make the robot turn towards the sensor with the higher reading).

<center>
<br>
<img width="100%" src='/images/mbrl/braitenberg.svg'>
<br>
Figure 15: Braitenberg Vehicle Model (similar to the navigation done by some insects)
</center>

However, this model cannot handle navigation around obstacles, and this is why it is usually implemented with other planning and navigation models, where switching between them is done based on the situation. Our example will show such a combination.

### Simple Automata

Under this category we have Bug 1 and Bug 2, which are also considered reactive navigation methods.

These methods have the following assumptions:

- There are sensors for nearby obstacles (like Lidar)
- The position of the robot as well as the goal is always known in the world coordinates

Based on that, the Bug 2 algorithm has the following logic:

1. Define the straight path from the robot starting position towards the goal (Line M).
2. Follow the line.
3. If the robot encounters an obstacle on that line, turn right around it.
4. Keep turning right around the obstacle until a new point on Line M, closer to the goal than the point of departure, is found: go to that point and resume following the line.


## Map-based Planning
 
These methods utilize a map representation of the environment. Based on the nature of this representation, we have graph-based methods and occupancy grid methods (Figure 16).

<center>
<br>
<img width="100%" src='/images/mbrl/gridvsgraph.svg'>
<br>
Figure 16: Map representation methods, for the same map: occupancy grid (left) or graph (right). Generated with AI by author.
</center>


### Graph-based

A graph is a mathematical structure that contains two elements:

- Vertices (or Nodes): In the planning case, they represent positions in the environment (or poses) attached to specific coordinates. In this case it is called an "embedded graph".
- Edges: they link the vertices together, and represent in this case a possible path between two vertices. In case they are directed, the graph is called a "directed graph". Values such as the cost of crossing (usually distance, but can be also curvature or terrain roughness), exact path shape or speed limit can be attached to edges.

Traversing from a starting node to a destination node in a graph, while keeping the edge costs to a minimum, is the definition of graph search problems, which are equivalent to planning the optimal path.

In these graph methods we also categorize some (or all) of the nodes under one of two sets:

1. **The explored set**: these are the already visited nodes during the search: the program already checked them (and reached them). At the start we usually have one node there: the starting node.

2. **The Frontier**: all the nodes in direct connection with the explored set, and not yet explored.


#### Breadth First Search

In this case, as the name suggests, each child node on a specific "depth" (order of steps) from the starting node will be examined, before any node at a higher depth, as Figure 17 shows below.

The order of examination of this set (actually the Frontier here) is simple: first-in first-out, so it is an ordered set.

<center>
<br>
<img width="100%" src='/images/mbrl/graphsearch.svg'>
<br>
Figure 17: Breadth First Search, UCS and A* on the same graph. The numbers are the order of visiting the nodes and the found path is in red. Breadth First ignores the edge costs, UCS finds the cheapest path but searches in all directions, and A* finds the same path while visiting far fewer nodes. Generated with AI by author.
</center>


#### Uniform Cost Search (UCS)

In this method, we optimize a bit further over breadth-first. Namely, we check the nodes in the frontier starting from the node of the lowest value of this function:

$$ f(v) = g(v) + h(v) $$

Where:

- $g(v)$ is the *cost to come* to this node from the starting node: easily found by adding the costs of the linking edges
- $h(v)$ is the *cost to go* from this node to the destination node: not easily found, as the edges on that path are not explored yet.

In UCS we approximate the second term to 0, which means we choose the node $v^{\ast}$:

$$v^{\ast}=\arg\min_{v} f(v)= \arg\min_{v} g(v)$$


#### A\*/D\*

One may note here that $h(v)$ can be estimated in different ways, but there is always a minimum path length that cannot be shortened more. An estimate that never exceeds the real cost is exactly the special case we're interested in, called an **admissible estimate**. A consequence of that is the guarantee that such a search method would always find the optimal path. In the **A star** method this is fulfilled by using the euclidean distance between nodes, which is the minimum distance between two points. This, however, is after assuming that the cost is related only to distances.

Figure 18 shows how such a search works in the graph.

<center>
<br>
<img width="100%" src='/images/mbrl/astarWorkflow.svg'>
<br>
Figure 18: A* Workflow
</center>

Another popular extension of the A\* method is the D\* method, in which the cost map (basically the pre-calculated edge costs) can be modified quickly, only locally, to adapt to new changes in the environment (ex. newly discovered obstacles), and the occupancy grid can have continuous values for its cells (between 0 and 1). D\* then supports incremental cheap replanning. Therefore, the feature of the D\* method is its ability to change the cost map mid-movement, as sensors have limited accuracy and the robot discovers new parts each time through its movement.


### Occupancy Grid

Occupancy Grid representation in its simplest form is dealing with the environment space as a set of square cells, with a value of 1 if the cell represents an obstacle or 0 if it is free. Three assumptions are usually made here:

- The robot works within this set of cells
- The robot occupies one cell at each given moment
- The robot moves within the neighbour cells (in 8 or fewer directions)

Using an Occupancy Grid and given that the goal is known we can calculate a **distance map** (a cost map), in which every free cell has a value representing the shortest distance to the goal. Then starting from any position of the robot, finding the optimal path is a matter of "rolling down the hill" by choosing the neighbouring cell with the least cost every step. This path, however, should be completed by another local navigation policy between cells, such as the Braitenberg Vehicle model.

One final note here is that planning methods like A\* can be applied here; however, the "cost to go" is no longer an approximation, it is the exact minimum distance to the goal node.


### Distance Map (Cost Map)

However, calculating the map is the slow step here. Namely, the cost for every cell is the euclidean distance $\sqrt{\Delta_x^2 + \Delta_y^2}$ (or the Manhattan distance) between that cell and its neighbour of the lowest cost, added to the cost of that neighbour. We start calculating from the goal cell, where the cost should be 0, similar to the Breadth First Search that we explored earlier (with the goal as the root node). The workflow is illustrated in Figure 19.

The first note here is the need for multiple iterations to find the optimal cost for every cell, which will take into account avoiding obstacles. Namely, for a grid of $N \times N$ cells, $O(N)$ iterations with $O(N^2)$ steps each. This is a huge computational load, that is also tied to a specific goal (but any starting cell can be chosen).

As a side note for the occupancy grid, we may want to do a "dilation" process for obstacle borders in all directions if:

- The robot size is bigger than one cell; the dilation kernel should be equal to the difference
- The robot moves at higher speed, which should also influence that kernel to avoid collisions

<center>
<br>
<img width="100%" src='/images/mbrl/maprepresentations2.svg'>
<br>
Figure 19: Distance Map calculation in an occupancy grid
</center>

It's important to note here that the cost should be defined based on the desired criteria, which could be:

- movement distance
- curvature of path (turning angles)
- time needed to reach the goal
- terrain of crossed areas (stairs, rough ground)


### Roadmap Planning

In the occupancy grid representation, a cost map has to be calculated first, which is attached to one goal; this phase is called the **Planning Phase** (similar to background planning defined in MBRL methods). The next phase is the **Query Phase** (similar to decision-time planning), where we also feed the starting position of the robot.

To avoid the limitation of defining a fixed goal for the cost map, another set of methods, called Roadmap Planning, was proposed. The idea of these methods is simple:

If we define the path costs between a set of proposed nodes in the space, we can apply algorithms like A\* on that graph to reach the final goal, without the need to calculate a cost map, or define a fixed goal. However, reaching the starting node at first and "getting off" from the final node to the goal location should be planned by another local method like Bug 2 or the Braitenberg Vehicle.

**How do we select the nodes?**

We can make a uniform distribution of the nodes across space. However, there is a more efficient selection method, namely by finding the distance of each pixel (cell) to its closest obstacle, then thinning this map to its peak points, which give the edges between nodes. This is, however, a slow method for large maps.

Another alternative is **Probabilistic Roadmap Methods (PRM)**.

#### PRM (Probabilistic Methods)

In this variant the roadmap nodes are chosen as follows:

1. Random distribution of nodes over the space.
2. Try to connect each node to every other node with an edge (in an obstacle-free path). That edge will have a cost and path assigned to it.
3. Repeat steps 1 and 2 multiple times, calculating the connectivity ratio each time (average edges per node), then select the roadmap of the highest ratio.

After building the roadmap, methods like A\* can be used to traverse from the starting location to the end location, using the cost of the edges. Vertices (Nodes) in this graph will be embedded, i.e. saving the coordinates in each node, and as a result the computationally expensive planning step (of calculating the cost map for each goal) will be much lighter. However, one important practical note is that not all robots have the same movement capabilities; this requires enforcing limitations on the shape of paths that can be drawn between nodes. Namely, we don't need just obstacle-free paths, but also **drivable paths** based on the robot model we have. Unlike A\* methods, PRM cannot guarantee an optimal path or even finding a path at all, due to its random sampling step.


#### Drivable Paths Based on the Motion Model of the Vehicle

The problem with the last method (PRM) is that the robot cannot always follow the exact path of the edges, because of its motion model: for example, is the curvature doable? Is returning backwards an option?

Namely, given a path associated with an edge, whose two states are as follows:

$$
\begin{aligned}
P_0 &= (x_0,y_0,\theta_0 ) \cr
P_{target} &= (x_{target},y_{target},\theta_{target} )
\end{aligned}
$$

We can define the speed $v$ and steering angle $\gamma$ needed to move between the two poses in steps of $\Delta t$ (based on the bicycle model) as follows:

$$v = \frac{\sqrt{\Delta x^2 + \Delta y^2}}{\Delta t}$$

$$
\gamma = \arctan{\frac{L \times \Delta \theta / \Delta t}{v}}
$$

Where $L$ is the robot wheelbase length. For reference, the robot bicycle model is shown in Figure 20.

<center>
<br>
<img width="100%" src='/images/ros2starter/bimodel.svg'>
<br>
Figure 20: Bicycle Forward Model representing the motion model
</center>

The solution to make planning methods compatible with the motion models of robots is to define and utilize a set of possible movement segments (primitives) by the robot. We mention two of these methods below:

- **Dubins Paths**: This method defines the shortest path linking two poses together with a specific curvature (with an upper limit). So it takes the start and end poses as inputs. An alternative to Dubins paths which defines backwards movement as well is the Reeds-Shepp path planner.

- **Lattice Paths**: Unlike Dubins paths, it defines multiple target poses based on the starting pose and a given motion model of the robot.

In lattice paths the curvature $k$ of the segment primitives is used to vary these options. This curvature is the inverse of the radius of that curve (this means a straight line has zero curvature). It is also related to the steering angle as below, which will also enable us to denote the maximum curvature for a robot:

$$k_m = \frac{\tan \gamma_m}{L} = \frac{1}{r}$$

So for example Lattice paths can define three possible values for the curvature $k$ from a given set $\lbrace 1,0,-1 \rbrace$ with two values for the velocity $v \in \lbrace 1,-1 \rbrace$, and every possible pair of these will define a possible segment (3×2=6 pairs).

Practically we start from the starting position of the robot, grow all the possible primitives of the lattice paths and delete the ones colliding with obstacles or other edges.

Therefore lattice has some features over Dubins:

- We control (and know in advance) the cost of every segment, which could be related to the curvature as well as the path length.
- In some common forms of lattice, the edges integrate well with square cells in a grid; this makes defining a path along the cells and then converting it in terms of lattice segments a very straightforward approach. Figure 21 shows this idea of integration.

<center>
<br>
<img width="100%" src='/images/mbrl/lattice.svg'>
<br>
Figure 21: Lattice planner fitting with a grid
</center>

It is worth noting that the lattice planner shown in the figure is only one of the possible definitions for the paths; other definitions of the curves (like the ones in the [SBPL package](https://github.com/sbpl/sbpl) of the Search-Based Planning Lab [17]) are also possible.


#### Planning in Configuration Space with Rapidly-exploring Random Trees (RRT)

This method can be seen as an incremental PRM guided by Dubins planner primitives (that is also compatible with the robot motion model).

The algorithm for RRT goes as follows:

1. Initiate the set $Nodes = \lbrace (x_0,y_0,\theta_0) \rbrace$, of only the robot starting pose.
2. While $Size(Nodes) \lt N$:
    1. Sample a random robot pose $(x,y,\theta)$ in the free space.
    2. Try to link this new pose to the nearest pose of the set $Nodes$ using Dubins paths or Braitenberg Vehicles.
    3. If no collision-free path is found, skip and return to the sampling step.
    4. If a path is found, add the new pose to the $Nodes$ set.
3. Repeat the loop in step 2 several times until a good enough coverage of the space is found.

This is one of the simplest variants of RRT methods. As advantages for this method we see:

- Random sampling can be done multiple times until a graph with good coverage of the space is found.
- Unlike PRM where samples have to be at a certain distance from obstacles regardless of the robot pose, in RRT the shape of the robot with its pose can be involved in sampling, and as a result a bigger range of movements is allowed.

As disadvantages:

- The path found with RRT is not guaranteed to be optimal.
- There is always a final "jump" from the last node to the final goal.


#### Curvature Polynomial

The problem with the previous methods utilizing Dubins Paths or Lattice Primitives is that (although they are feasible for the robot motion model and continuous over the distance and rotation angle) they are not continuous in the steering angle (or equivalently curvature) space. The robot is supposed to turn its steering sometimes instantly from $-\frac{\pi}{3}$ to $\frac{\pi}{3}$, which is not realistic, as there should be a small time step in which this change of $\gamma$ is happening. As a result, the robot cannot follow these paths exactly, so it drifts from them, and in the worst case these paths are no longer possible due to collisions.

That's why the methods of **Continuous Curvature paths** were proposed. In fact, it was long known that driving roads of real traffic have to be of continuous curvature for smooth driving. One method suggests making the curvature $k$ a *continuous* function of the distance passed $s$, therefore making any change between two given curvatures a smooth process.

To view exact models of these methods, please refer to chapter 6 of Peter Corke's robotics book [16].


## The Example

The source code is [available here on Gitlab](https://gitlab.com/engyasin/mbrl4pathplanning).

The overview above gives a fairly complete map of the path planning and navigation methods, especially for mobile robots. We can also note that these methods fall into two categories: **global planners** (like A\* or RRT), which plan a whole path over a map, and **local planners or navigators** (like Dubins paths, lattice primitives or Braitenberg vehicles), which decide the next motion from the robot's surroundings. Lattice primitives sit in between: each one is a local motion, but connected into a graph they give a global planner a map that respects how the robot can move. That is how our baseline uses them.

<center>
<br>
<img width="100%" src='/images/mbrl/leveledplanning.svg'>
<br>
Figure 22: Global and Local Planners
</center>

Our example uses both levels (Figure 22), as most real robots do: a global planner (a state lattice searched with A\*) plans the path once, and a local reactive controller follows it. Then we ask where learning can help: can an RL agent replace the local controller, or correct it, and does learning a world model (MBRL) make that cheaper?

### The environment

The robot is a bicycle (car-like) model that drives through procedurally generated indoor maps of 150×150 px, with rooms split by binary space partitioning and one door per wall (Figure 23). At a scale of 1 px ≈ 5 cm and 1 step ≈ 0.25 s, it is a 40 cm robot with a top speed of about 1 m/s (5 px per step), forwards or backwards, and a front-wheel steering angle of up to ±75°. Its actuators are rate-limited, so the speed and the steering angle cannot jump, which makes the robot more realistic and harder to control.

The floor is not perfect either: a smooth traction field (up to 12 % loss of grip), wheel slip, steering noise and a small sideways drift disturb every step. Only the simulated robot feels these disturbances; the planner and the controller use the nominal motion model, as they would on a real robot.

<center>
<br>
<img width="100%" src='/images/mbrl/pipeline.png'>
<br>
Figure 23: One of the maps: walls (green), the state lattice (grey), the A* path (yellow) and the driven path (magenta)
</center>

An episode samples a map from a pool of 8 training maps, a goal, and a start 15 to 250 px away from it (straight-line distance). The robot has 250 steps to reach the goal, which counts as reached when the step's path passes within 3 px of it.

### The baseline: state lattice + A\* + path follower

The baseline is a classical pipeline with no learning in it:

1. **State lattice:** a breadth-first flood over $(x, y, \theta)$ from a start pose, using six motion primitives (±5 px straight or turning by ±45°) as edges, as in Figure 21 [18]. End poses are binned to 4 px × 45°; a new bin becomes a node, an occupied bin just receives the edge, which closes loops and gives A\* real alternatives. The lattice is built once per map (about 1 s) and reused for every goal.
2. **A\*** [19] searches the lattice once per episode. The costs are in pixels (arc length plus a turning and a reversing penalty), so the straight-line heuristic stays admissible.
3. **Path follower:** a Braitenberg-style seek-and-avoid controller [15] with 13 range sensors, which chases a "carrot" 12 px ahead along the A\* path. The carrot must stay in line of sight, otherwise the robot deadlocks at doorway corners. A collision guard checks the arc swept in the next two steps and repairs the steering if needed. There is no replanning. Figure 24 shows the whole pipeline on one episode.

<center>
<br>
<img width="100%" src='/images/mbrl/gif/baseline.gif'>
<br>
Figure 24: The baseline on one evaluation episode: the lattice is flooded breadth-first over the map (newest edges in cyan), A* plans on it (yellow), and the follower drives the plan (magenta). It reaches the goal in 66 steps.
</center>

### The RL framework

The same simulator is wrapped as a Gymnasium environment, so the navigation problem becomes an MDP:

**State (observation):** a vector in the robot's own frame, roughly in $[-1, 1]$:

- 13 range readings over a 170° field of view (max. range 14 px), measured from the robot's body
- the goal: $\tanh(d/50)$ of its distance $d$, and the cosine and sine of its bearing
- the measured wheel speed and steering angle, which lag the command because of the rate limits
- the next 4 waypoints of the A\* path, rotated into the robot's frame
- for residual agents, also the follower's current command $(v_{base}, \gamma_{base})$

**Actions:** two types, one per family of algorithms:

- *discrete*: the motion primitives of the lattice (DQN)
- *residual*: a bounded correction $(\Delta v, \Delta \gamma) \in [-1, 1]^2$ added to the follower's command, so the agent starts from the baseline and only learns what to change (SAC, PPO):

$$ v = v_{base} + 0.3\, \Delta v \, v_{max}, \qquad \gamma = \gamma_{base} + 0.3\, \Delta \gamma \, \gamma_{max} $$

**Reward:**

$$ r_t = 16 \cdot \mathbb{1}[\text{goal reached}] - 2 \cdot \mathbb{1}[\text{wall contact}] - 0.1 + \gamma \Phi(s_{t+1}) - \Phi(s_t), \qquad \Phi(s) = -0.02\, d(s) $$

The last two terms are potential-based shaping on the Euclidean distance $d$ to the goal: they give a dense signal at every step, and provably do not change the optimal policy [20] ($\gamma$ here is the discount factor, not the steering angle).

**Tested models** (all single-file implementations in the style of CleanRL [21]):

- **DQN** [22] (with Double Q-learning [23]) on 12 primitives (±2.5 or ±5 px, straight or ±45°) + A\* waypoints, 1M steps
- **PPO** [24] residual, 1M steps
- **SAC** [25] residual [26, 27], 400k steps
- **SAC residual + wheel shift:** a constant 8° steering bias from step 40k on, 100k steps
- **Dyna-SAC residual**, 100k steps (see below)
- **Dyna-SAC residual + MPC 2**, 100k steps
- **Dyna-SAC residual + wheel shift:** the same 8° bias from step 40k on, 100k steps

**Dyna-SAC** follows the Dyna framework [2, 28] from the DYNA section of part one, with SAC as the learner. The world model is a small network that predicts, from the observation and the command sent to the wheels, the robot's pose change, whether the move ends in a wall contact, and the reward. Everything else is known: the map, the A\* path and the follower, so an imagined next observation is computed exactly at the imagined pose. That split is realistic, since a deployed robot has its map, while its own motion (floor, tyres, load) is what keeps changing. Every SAC batch is half real transitions (direct RL) and half imagined ones (indirect RL). An imagined transition starts from a real replay state, takes the current policy's action and makes one step in the model, so model errors cannot compound over long rollouts [29]. This is background planning. The **MPC 2** variant adds decision-time planning: at each step, 32 candidate first actions (the policy's mean, the plain follower and 30 samples from the policy) are each rolled out 2 steps in the model and scored by their imagined rewards plus the learned Q-value at the end; the best one is executed.

### Results

All models are evaluated on the same 200 episodes, each with the same map, start, goal and floor noise for every model, once on the training maps and once on 8 maps never seen in training. The policies act deterministically (except the MPC candidates). Each method was trained with one seed, so with 200 episodes, 1 % is 2 episodes, and differences of 1-2 % in success are within noise. Figure 25 shows some of these episodes, and Table 1 the averaged results.

<center>
<br>
<img width="100%" src='/images/mbrl/gif/compare.gif'>
<br>
Figure 25: Four evaluation episodes for the baseline and five trained agents, each robot starting from the same pose. In the last episode, every robot has a worn wheel (8° steering bias): the baseline needs 95 steps and 13 wall contacts, while all learned policies reach the goal in 40 to 47 steps without one.
</center>

Table 1: Evaluation on 200 episodes, training maps / unseen maps. Steps are averaged over successful episodes; "path" is the driven length over the straight-line distance. Bold marks the best value in each column.

| policy | success | steps to goal | wall contacts | path |
|---|---|---|---|---|
| baseline (lattice + A\* + follower) | 96.5 % / 98.0 % | 39.0 / 37.7 | 8.38 / 4.76 | 1.31 / 1.36 |
| DQN, 12 primitives, 1M steps | 94.5 % / 95.0 % | 36.1 / 37.8 | 6.79 / 7.38 | 1.41 / 1.55 |
| PPO residual, 1M steps | 96.0 % / 94.5 % | 34.2 / 33.0 | 2.67 / 10.61 | 1.39 / 1.41 |
| SAC residual, 400k steps | 97.0 % / **99.0 %** | **30.7** / 30.5 | 5.62 / 1.94 | 1.30 / 1.35 |
| Dyna-SAC residual, 100k steps | 96.5 % / **99.0 %** | 31.2 / 30.8 | 5.06 / **1.20** | **1.29** / 1.35 |
| Dyna-SAC residual + MPC 2, 100k steps | **98.5 %** / 97.5 % | 31.0 / **29.8** | **2.42** / 6.09 | **1.29** / **1.33** |

> **Finding 1:** At least one RL model outperformed the baseline on the unseen maps in every metric: in success rate (SAC residual and Dyna-SAC, 99.0 % vs. 98.0 %), in wall contacts (Dyna-SAC, 1.20 vs. 4.76 per episode), in the number of steps (SAC residual is about 20 % faster: 30.5 vs. 37.7 steps) and in path length (Dyna-SAC + MPC 2, 1.33 vs. 1.36). The gain in success is small (2 episodes out of 200); the clear gains are speed and wall contacts. The best values all came from residual agents: correcting a working controller is easier to learn than replacing it.

Decision-time planning (MPC 2) did not pay off consistently: it was the best policy on the training maps, but not on the unseen ones, and it makes every step 17 times slower (17 ms instead of 1 ms).

<center>
<br>
<img width="100%" src='/images/mbrl/learning_speed.png'>
<br>
Figure 26: Learning speed on the training episodes: mean return, steps and wall contacts per episode over the real environment steps (mean per 5k steps, smoothed over 25k). All agents learn from step 5k on; before that (shaded) they drive the follower plus noise.
</center>

> **Finding 2:** Model-based RL (Dyna-SAC) reached the same performance as model-free SAC in the three metrics with a quarter of the real samples (100k vs. 400k real steps). From 15k steps on, its training episodes already have a higher return, fewer steps and fewer wall contacts than SAC's average at the end of its first 100k (80-100k). Figure 26 shows this learning speed. 100k steps is still quite a lot, but the ratio is a great leap for environments where real samples are hard to collect (in our case, the simulation itself). The price is computation: imagining half of every batch makes each real step about 7 times slower to train (28 vs. 205 steps per second), so Dyna-SAC's 100k steps took about an hour, nearly twice as long as SAC's 400k (about 33 minutes). The trade only pays off when real steps cost more than computation, as on a real robot.

#### Testing worn wheel bias

To simulate a special case where the robot's wheel has a steering bias (a bent or worn wheel, or a misaligned servo), we add a constant offset to the steering angle that moves the robot. The robot cannot measure it: its steering reading does not include the offset, so it can only notice the bias from how it actually moves. We trained SAC residual and Dyna-SAC residual with this bias inserted mid-training (8° from step 40k on), then evaluated them, all the other models and the baseline with two biases: 8° and 20° (Table 2).

Table 2: Evaluation with a steering bias on the training maps: success / wall contacts per episode. Only the two "shifted" models ever drove the biased robot.

| policy | 8° | 20° |
|---|---|---|
| baseline (lattice + A\* + follower) | 89.0 % / 25.2 | 64.5 % / 50.3 |
| DQN, 12 primitives, 1M | 92.5 % / 14.6 | 52.5 % / 72.5 |
| PPO residual, 1M | 95.0 % / 7.8 | 66.0 % / **34.7** |
| SAC residual, 400k | 94.0 % / 11.4 | 59.0 % / 62.0 |
| Dyna-SAC residual, 100k | 93.0 % / 10.5 | 54.0 % / 54.7 |
| Dyna-SAC residual + MPC 2, 100k | 93.5 % / 14.7 | 59.0 % / 68.5 |
| SAC residual, shifted to 8° at 40k | 96.5 % / 7.1 | **71.5 %** / 42.7 |
| Dyna-SAC residual, shifted to 8° at 40k | **97.0 %** / **5.0** | 62.0 % / 46.5 |

> **Finding 3:** The RL models were able to adapt to the changed robot when they trained on it: with the 8° bias, both shifted models reach 96.5-97.0 %, against 89.0 % for the baseline and 92.5-95.0 % for the models that never saw it, and they still drive the original robot as well as before (97.0 % for SAC and 98.5 % for Dyna-SAC on the training maps without the bias). The shifted SAC residual also handled the higher bias of 20° better than the baseline (71.5 % vs. 64.5 %), despite the drop in performance for everyone. The shifted Dyna-SAC did not (62.0 %).


# Final Conclusion

In this example, RL did not replace the classical planner; it improved it. The A\* plan on the lattice still provides the global structure, and a residual agent learned a bounded correction to the local controller. With that, the robot reached its goals about 20 % faster, with fewer wall contacts, on maps it had never seen, and it could adapt to a robot whose wheel changed, something a hand-tuned controller cannot do without being re-tuned by hand. Learning the correction was also easier than learning the whole controller: the SAC-based residual agents did better than DQN, which drives the motion primitives itself, with less training (100-400k vs. 1M steps).

The model-based variant added sample efficiency on top: Dyna-SAC matched SAC's final performance with a quarter of the real interactions. The key was to learn only what is uncertain, the robot's own motion, and to keep what is known (the map, the plan, the follower and the reward's structure) exact, and to imagine only one step ahead from real states. The costs were more computation per real step, and decision-time planning (MPC) that did not pay for its 17-fold slowdown. This is the trade-off MBRL offers in general [1, 3]: computation instead of real experience, which is worth it whenever experience is the expensive part, as it is for a real robot.


# Deep into References

- **Peter Corke - Robotics, Vision and Control (3rd ed., Python edition)** [16]: a practical, code-first textbook that covers mobile robot navigation (Braitenberg vehicles, bug algorithms, distance transforms, D\*, PRM, lattices, RRT) with the Robotics Toolbox for Python. Read the navigation chapters with the toolbox open and rerun the examples; it is the fastest way to get the methods of this post working.
- **Steven LaValle - Planning Algorithms** [30]: the theoretical reference on motion planning: configuration spaces, discrete and sampling-based planning (PRM, RRT), differential constraints and planning under uncertainty. It is freely available online and best used as a reference: read the chapter of the method you need rather than cover to cover.
- **PythonRobotics** [31]: a large collection of short, readable Python implementations of localization, mapping, path planning (A\*, D\*, RRT, state lattices, Dubins paths) and path tracking, each with an animation. Good for seeing an algorithm work in minutes. A future project of mine is an RL interface for its existing planners and controllers, so that learned agents like the ones above can be tested on the same tasks.
- **OMPL, the Open Motion Planning Library (C++)** [32]: the standard library of sampling-based planners (PRM, RRT, RRT\*, KPIECE and many more) behind one abstract interface. The user provides the state space and the collision checker, OMPL provides the planners, so it fits any robot; it is the planning engine behind MoveIt in ROS and has Python bindings. Start with its tutorials and its benchmarking tool.
- **SBPL, the Search-Based Planning Library** [17]: graph-search planners (ARA\*, AD\*, R\*) on lattices of motion primitives over $(x, y, \theta)$, the same lattice idea as our baseline, from Maxim Likhachev's lab at CMU. It includes scripts to generate motion primitives and examples; read it to see anytime and incremental search on lattices.


*All images are generated by author, unless otherwise stated.*

Let's connect: [Github](https://github.com/engyasin) | [Medium](https://medium.com/@mryasinusif) | [LinkedIn](https://www.linkedin.com/in/engyasinyousif/?originalSubdomain=de) | [X](https://x.com/YasinYousif001)


# References

[1] Murphy, K. P. (2025). *Reinforcement learning: An overview* (arXiv:2412.05265). arXiv. <https://arxiv.org/abs/2412.05265>

[2] Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction* (2nd ed.). MIT Press.

[3] Moerland, T. M., Broekens, J., Plaat, A., & Jonker, C. M. (2023). Model-based reinforcement learning: A survey. *Foundations and Trends in Machine Learning, 16*(1), 1–118. <https://doi.org/10.1561/2200000086>

[4] Schrittwieser, J., Antonoglou, I., Hubert, T., Simonyan, K., Sifre, L., Schmitt, S., Guez, A., Lockhart, E., Hassabis, D., Graepel, T., Lillicrap, T., & Silver, D. (2020). Mastering Atari, Go, chess and shogi by planning with a learned model. *Nature, 588*(7839), 604–609. <https://doi.org/10.1038/s41586-020-03051-4>

[5] Coulom, R. (2007). Efficient selectivity and backup operators in Monte-Carlo tree search. In H. J. van den Herik, P. Ciancarini, & H. H. L. M. Donkers (Eds.), *Computers and Games (CG 2006)* (pp. 72–83). Springer. <https://doi.org/10.1007/978-3-540-75538-8_7>

[6] Kocsis, L., & Szepesvári, C. (2006). Bandit based Monte-Carlo planning. In J. Fürnkranz, T. Scheffer, & M. Spiliopoulou (Eds.), *Machine Learning: ECML 2006* (pp. 282–293). Springer. <https://doi.org/10.1007/11871842_29>

[7] Silver, D., Huang, A., Maddison, C. J., Guez, A., Sifre, L., van den Driessche, G., Schrittwieser, J., Antonoglou, I., Panneershelvam, V., Lanctot, M., Dieleman, S., Grewe, D., Nham, J., Kalchbrenner, N., Sutskever, I., Lillicrap, T., Leach, M., Kavukcuoglu, K., Graepel, T., & Hassabis, D. (2016). Mastering the game of Go with deep neural networks and tree search. *Nature, 529*(7587), 484–489. <https://doi.org/10.1038/nature16961>

[8] Silver, D., Schrittwieser, J., Simonyan, K., Antonoglou, I., Huang, A., Guez, A., Hubert, T., Baker, L., Lai, M., Bolton, A., Chen, Y., Lillicrap, T., Hui, F., Sifre, L., van den Driessche, G., Graepel, T., & Hassabis, D. (2017). Mastering the game of Go without human knowledge. *Nature, 550*(7676), 354–359. <https://doi.org/10.1038/nature24270>

[9] Silver, D., Hubert, T., Schrittwieser, J., Antonoglou, I., Lai, M., Guez, A., Lanctot, M., Sifre, L., Kumaran, D., Graepel, T., Lillicrap, T., Simonyan, K., & Hassabis, D. (2018). A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play. *Science, 362*(6419), 1140–1144. <https://doi.org/10.1126/science.aar6404>

[10] Bertsekas, D. P. (2022). *Lessons from AlphaZero for optimal, model predictive, and adaptive control*. Athena Scientific.

[11] Deisenroth, M. P., & Rasmussen, C. E. (2011). PILCO: A model-based and data-efficient approach to policy search. In *Proceedings of the 28th International Conference on Machine Learning (ICML)* (pp. 465–472). Omnipress.

[12] Chua, K., Calandra, R., McAllister, R., & Levine, S. (2018). Deep reinforcement learning in a handful of trials using probabilistic dynamics models. In *Advances in Neural Information Processing Systems 31* (pp. 4754–4765). <https://arxiv.org/abs/1805.12114>

[13] Ha, D., & Schmidhuber, J. (2018). Recurrent world models facilitate policy evolution. In *Advances in Neural Information Processing Systems 31* (pp. 2450–2462). <https://arxiv.org/abs/1809.01999>

[14] Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T. (2023). *Mastering diverse domains through world models* (arXiv:2301.04104). arXiv. <https://arxiv.org/abs/2301.04104>

[15] Braitenberg, V. (1984). *Vehicles: Experiments in synthetic psychology*. MIT Press.

[16] Corke, P. (2023). *Robotics, vision and control: Fundamental algorithms in Python* (3rd ed.). Springer.

[17] Likhachev, M. (n.d.). *SBPL: Search-based planning library* [Computer software]. GitHub. <https://github.com/sbpl/sbpl>

[18] Pivtoraiko, M., Knepper, R. A., & Kelly, A. (2009). Differentially constrained mobile robot motion planning in state lattices. *Journal of Field Robotics, 26*(3), 308–333.

[19] Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics, 4*(2), 100–107.

[20] Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. In *Proceedings of the Sixteenth International Conference on Machine Learning* (pp. 278–287). Morgan Kaufmann.

[21] Huang, S., Dossa, R. F. J., Ye, C., Braga, J., Chakraborty, D., Mehta, K., & Araújo, J. G. M. (2022). CleanRL: High-quality single-file implementations of deep reinforcement learning algorithms. *Journal of Machine Learning Research, 23*(274), 1–18.

[22] Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., Riedmiller, M., Fidjeland, A. K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S., & Hassabis, D. (2015). Human-level control through deep reinforcement learning. *Nature, 518*(7540), 529–533.

[23] van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. In *Proceedings of the AAAI Conference on Artificial Intelligence, 30*(1), 2094–2100.

[24] Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal policy optimization algorithms* (arXiv:1707.06347). arXiv.

[25] Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. In *Proceedings of the 35th International Conference on Machine Learning* (pp. 1861–1870). PMLR.

[26] Johannink, T., Bahl, S., Nair, A., Luo, J., Kumar, A., Loskyll, M., Ojea, J. A., Solowjow, E., & Levine, S. (2019). Residual reinforcement learning for robot control. In *2019 International Conference on Robotics and Automation (ICRA)* (pp. 6023–6029). IEEE.

[27] Silver, T., Allen, K., Tenenbaum, J., & Kaelbling, L. (2018). *Residual policy learning* (arXiv:1812.06298). arXiv.

[28] Sutton, R. S. (1991). Dyna, an integrated architecture for learning, planning, and reacting. *ACM SIGART Bulletin, 2*(4), 160–163.

[29] Janner, M., Fu, J., Zhang, M., & Levine, S. (2019). When to trust your model: Model-based policy optimization. In *Advances in Neural Information Processing Systems 32*.

[30] LaValle, S. M. (2006). *Planning algorithms*. Cambridge University Press.

[31] Sakai, A., Ingram, D., Dinius, J., Chawla, K., Raffin, A., & Paques, A. (2018). *PythonRobotics: A Python code collection of robotics algorithms* (arXiv:1808.10703). arXiv.

[32] Şucan, I. A., Moll, M., & Kavraki, L. E. (2012). The Open Motion Planning Library. *IEEE Robotics & Automation Magazine, 19*(4), 72–82.

