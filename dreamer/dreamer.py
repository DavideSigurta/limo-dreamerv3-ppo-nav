# SOURCE: NaturalDreamer (https://github.com/InexperiencedMe/NaturalDreamer) — adapted
import torch
import torch.nn as nn
from torch.distributions import kl_divergence, Independent, OneHotCategoricalStraightThrough, Normal
import os

from networks import RecurrentModel, PriorNet, PosteriorNet, RewardModel, ContinueModel, MLPEncoder, MLPDecoder, Actor, Critic
from utils import computeLambdaValues, Moments
from buffer import ReplayBuffer


class Dreamer:
    def __init__(self, observationShape, actionSize, actionLow, actionHigh, device, config):
        self.observationShape   = observationShape
        self.obs_dim            = observationShape[0]
        self.actionSize         = actionSize
        self.config             = config
        self.device             = device

        self.recurrentSize  = config.recurrentSize
        self.latentSize     = config.latentLength*config.latentClasses
        self.fullStateSize  = config.recurrentSize + self.latentSize

        self.actor           = Actor(self.fullStateSize, actionSize, actionLow, actionHigh, device,                                  config.actor          ).to(self.device)
        self.critic          = Critic(self.fullStateSize,                                                                            config.critic         ).to(self.device)
        self.encoder         = MLPEncoder(self.obs_dim, self.config.encodedObsSize,                                                  config.encoder        ).to(self.device)
        self.decoder         = MLPDecoder(self.fullStateSize, self.obs_dim,                                                          config.decoder        ).to(self.device)
        self.recurrentModel  = RecurrentModel(config.recurrentSize, self.latentSize, actionSize,                                     config.recurrentModel ).to(self.device)
        self.priorNet        = PriorNet(config.recurrentSize, config.latentLength, config.latentClasses,                             config.priorNet       ).to(self.device)
        self.posteriorNet    = PosteriorNet(config.recurrentSize + config.encodedObsSize, config.latentLength, config.latentClasses, config.posteriorNet   ).to(self.device)
        self.rewardPredictor = RewardModel(self.fullStateSize,                                                                       config.reward         ).to(self.device)
        if config.useContinuationPrediction:
            self.continuePredictor  = ContinueModel(self.fullStateSize,                                                              config.continuation   ).to(self.device)

        self.buffer         = ReplayBuffer(observationShape, actionSize, config.buffer, device)
        self.valueMoments   = Moments(device)

        self.worldModelParameters = (list(self.encoder.parameters()) + list(self.decoder.parameters()) + list(self.recurrentModel.parameters()) +
                                     list(self.priorNet.parameters()) + list(self.posteriorNet.parameters()) + list(self.rewardPredictor.parameters()))
        if self.config.useContinuationPrediction:
            self.worldModelParameters += list(self.continuePredictor.parameters())

        self.worldModelOptimizer    = torch.optim.Adam(self.worldModelParameters,   lr=self.config.worldModelLR)
        self.actorOptimizer         = torch.optim.Adam(self.actor.parameters(),     lr=self.config.actorLR)
        self.criticOptimizer        = torch.optim.Adam(self.critic.parameters(),    lr=self.config.criticLR)

        self.totalEpisodes      = 0
        self.totalEnvSteps      = 0
        self.totalGradientSteps = 0

    def worldModelTraining(self, data):
        # All the observations of the sequence are encoded
        encodedObservations = self.encoder(data.observations.view(-1, self.obs_dim)).view(self.config.batchSize, self.config.batchLength, -1)

        # Initialize the previous recurrent and latent states
        previousRecurrentState  = torch.zeros(self.config.batchSize, self.recurrentSize,    device=self.device)
        previousLatentState     = torch.zeros(self.config.batchSize, self.latentSize,       device=self.device)

        recurrentStates, priorsLogits, posteriors, posteriorsLogits = [], [], [], []
        for t in range(1, self.config.batchLength):

            # Update the recurrent state based on the previous recurrent state, previous latent state, and the action taken at the previous time step 
            recurrentState              = self.recurrentModel(previousRecurrentState, previousLatentState, data.actions[:, t-1])

            # Compute the prior and posterior distributions based on the current recurrent state and the encoded observation at the current time step
            _, priorLogits              = self.priorNet(recurrentState)
            posterior, posteriorLogits  = self.posteriorNet(torch.cat((recurrentState, encodedObservations[:, t]), -1))

            recurrentStates.append(recurrentState)
            priorsLogits.append(priorLogits)
            posteriors.append(posterior)
            posteriorsLogits.append(posteriorLogits)

            # Update the previous recurrent and latent states for the next time step
            previousRecurrentState = recurrentState
            previousLatentState    = posterior

        recurrentStates             = torch.stack(recurrentStates,              dim=1) # (batchSize, batchLength-1, recurrentSize)
        priorsLogits                = torch.stack(priorsLogits,                 dim=1) # (batchSize, batchLength-1, latentLength, latentClasses)
        posteriors                  = torch.stack(posteriors,                   dim=1) # (batchSize, batchLength-1, latentLength*latentClasses)
        posteriorsLogits            = torch.stack(posteriorsLogits,             dim=1) # (batchSize, batchLength-1, latentLength, latentClasses)
        fullStates                  = torch.cat((recurrentStates, posteriors), dim=-1) # (batchSize, batchLength-1, recurrentSize + latentLength*latentClasses)

        # The decoder tries to reconstruct the observations from the full states, and the reward predictor tries to predict the rewards from the full states
        reconstructionMeans        =  self.decoder(fullStates.view(-1, self.fullStateSize)).view(self.config.batchSize, self.config.batchLength-1, self.obs_dim)
        # ADAPT: fixed std=0.3 (was 1.0) for 23-dim vector obs.
        # Original std=1 was designed for 64x64x3 pixel obs (12288 dims → strong
        # total gradient despite per-pixel std=1). With 23-dim vectors the total
        # reconstruction gradient was ~60x weaker, stalling decoder learning.
        # Reconstruction loss confronts the predicted observation distribution with the actual observations, and the reward loss confronts the predicted reward distribution with the actual rewards
        reconstructionDistribution =  Independent(Normal(reconstructionMeans, 0.3), 1)
        reconstructionLoss         = -reconstructionDistribution.log_prob(data.observations[:, 1:]).mean()

        rewardDistribution  =  self.rewardPredictor(fullStates)
        rewardLoss          = -rewardDistribution.log_prob(data.rewards[:, 1:].squeeze(-1)).mean()

        priorDistribution       = Independent(OneHotCategoricalStraightThrough(logits=priorsLogits              ), 1)   # PriorDistribution (not detached) for computing posterior loss
        priorDistributionSG     = Independent(OneHotCategoricalStraightThrough(logits=priorsLogits.detach()     ), 1)   # PriorDistribution (detached) for computing prior loss
        posteriorDistribution   = Independent(OneHotCategoricalStraightThrough(logits=posteriorsLogits          ), 1)   # PosteriorDistribution (not detached) for computing posterior loss
        posteriorDistributionSG = Independent(OneHotCategoricalStraightThrough(logits=posteriorsLogits.detach() ), 1)   # PosteriorDistribution (detached) for computing prior loss

        priorLoss       = kl_divergence(posteriorDistributionSG, priorDistribution  )   # KL divergence between the posterior and prior distributions -> how much the posterior distribution diverges from the prior distribution?
        posteriorLoss   = kl_divergence(posteriorDistribution  , priorDistributionSG)   # KL divergence between the posterior and prior distributions -> how much the prior distribution diverges from the posterior distribution?
        freeNats        = torch.full_like(priorLoss, self.config.freeNats)  # Permits a certain amount of divergence between the posterior and prior distributions without incurring a loss penalty. This is used to prevent the model from overfitting to the training data and to encourage exploration in the latent space.

        priorLoss       = self.config.betaPrior*torch.maximum(priorLoss, freeNats)  # Trains the prior to be close to the posterior
        posteriorLoss   = self.config.betaPosterior*torch.maximum(posteriorLoss, freeNats)  # Regularizes the posterior to be close to the prior, but with a smaller weight
        klLoss          = (priorLoss + posteriorLoss).mean()

        worldModelLoss =  reconstructionLoss + rewardLoss + klLoss

        # If continuation prediction is enabled, compute the continuation loss and add it to the world model loss
        if self.config.useContinuationPrediction:
            continueDistribution = self.continuePredictor(fullStates)
            continueLoss         = nn.functional.binary_cross_entropy(continueDistribution.probs, (1 - data.dones[:, 1:]).squeeze(-1))
            worldModelLoss      += continueLoss.mean()

        # Backpropagation and optimization step
        self.worldModelOptimizer.zero_grad()
        worldModelLoss.backward()
        nn.utils.clip_grad_norm_(self.worldModelParameters, self.config.gradientClip, norm_type=self.config.gradientNormType)
        self.worldModelOptimizer.step()

        klLossShiftForGraphing = (self.config.betaPrior + self.config.betaPosterior)*self.config.freeNats
        metrics = {
            "worldModelLoss"        : worldModelLoss.item() - klLossShiftForGraphing,
            "reconstructionLoss"    : reconstructionLoss.item(),
            "rewardPredictorLoss"   : rewardLoss.item(),
            "klLoss"                : klLoss.item() - klLossShiftForGraphing}
        return fullStates.view(-1, self.fullStateSize).detach(), metrics

    # Behavior training involves generating imagined trajectories using the world model and updating the actor and critic networks based on these imagined experiences
    def behaviorTraining(self, fullState):
        recurrentState, latentState = torch.split(fullState, (self.recurrentSize, self.latentSize), -1) # Split the full state into recurrent and latent states
        fullStates, logprobs, entropies = [], [], []
        for _ in range(self.config.imaginationHorizon):
            action, logprob, entropy = self.actor(fullState.detach(), training=True)    # Generate an action based on the actor network
            recurrentState = self.recurrentModel(recurrentState, latentState, action)   # Update recurrent state based on the previous recurrent state, latent state, and the action taken
            latentState, _ = self.priorNet(recurrentState)  # Generate a latent state based on the prior network and the updated recurrent state

            fullState = torch.cat((recurrentState, latentState), -1)
            fullStates.append(fullState)
            logprobs.append(logprob)
            entropies.append(entropy)
        fullStates  = torch.stack(fullStates,    dim=1) # (batchSize*batchLength, imaginationHorizon, recurrentSize + latentLength*latentClasses)
        logprobs    = torch.stack(logprobs[1:],  dim=1) # (batchSize*batchLength, imaginationHorizon-1)
        entropies   = torch.stack(entropies[1:], dim=1) # (batchSize*batchLength, imaginationHorizon-1)

        predictedRewards = self.rewardPredictor(fullStates[:, :-1]).mean    # Predict the rewards for the imagined trajectories using the reward predictor network
        values           = self.critic(fullStates).mean # Predict the values for the imagined trajectories using the critic network
        continues        = self.continuePredictor(fullStates).mean if self.config.useContinuationPrediction else torch.full_like(predictedRewards, self.config.discount)    # Predict the continuation probabilities for the imagined trajectories using the continuation predictor network (if enabled), otherwise use a fixed discount factor
        lambdaValues     = computeLambdaValues(predictedRewards, values, continues, self.config.lambda_)    # Compute the lambda values for the imagined trajectories using the predicted rewards, predicted values, and continuation probabilities

        _, inverseScale = self.valueMoments(lambdaValues)   # Compute the low and high moments of the lambda values using the Moments class, and calculate the inverse scale for normalization
        advantages      = (lambdaValues - values[:, :-1])/inverseScale  # Compute the advantages, which represent how much better or worse the predicted rewards are compared to the predicted values, normalized by the inverse scale

        actorLoss = -torch.mean(advantages.detach()*logprobs + self.config.entropyScale*entropies)  # Compute the actor loss, which gives more weight to actions that lead to higher advantages and encourages exploration through the entropy term

        # Backpropagation and optimization step for the actor network
        self.actorOptimizer.zero_grad()
        actorLoss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.gradientClip, norm_type=self.config.gradientNormType)
        self.actorOptimizer.step()

        # Critic loss -> the critic is trained to predict the lambda values, which represent the expected returns for the imagined trajectories
        valueDistributions  =  self.critic(fullStates[:, :-1].detach())
        criticLoss          = -torch.mean(valueDistributions.log_prob(lambdaValues.detach()))

        # Backpropagation and optimization step for the critic network
        self.criticOptimizer.zero_grad()
        criticLoss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.gradientClip, norm_type=self.config.gradientNormType)
        self.criticOptimizer.step()

        metrics = {
            "actorLoss"     : actorLoss.item(),
            "criticLoss"    : criticLoss.item(),
            "entropies"     : entropies.mean().item(),
            "logprobs"      : logprobs.mean().item(),
            "advantages"    : advantages.mean().item(),
            "criticValues"  : values.mean().item()}
        return metrics

    # The environmentInteraction method allows the agent to interact with the environment for a specified number of episodes. It collects experiences, updates the replay buffer, and returns the average score over the episodes. The method can also be used for evaluation purposes without updating the replay buffer.
    @torch.no_grad()
    def environmentInteraction(self, env, numEpisodes, seed=None, evaluation=False, saveVideo=False, filename="videos/unnamedVideo", fps=30, macroBlockSize=16):
        scores = []
        for i in range(numEpisodes):
            recurrentState, latentState = torch.zeros(1, self.recurrentSize, device=self.device), torch.zeros(1, self.latentSize, device=self.device)   # Initialize the recurrent and latent states to zeros at the beginning of each episode
            action = torch.zeros(1, self.actionSize).to(self.device)    # Initialize the action to zeros at the beginning of each episode

            observation = env.reset(seed=(seed + self.totalEpisodes if seed else None)) # Reset the environment and get the initial observation. If a seed is provided, it is adjusted by the total number of episodes to ensure variability across episodes.
            encodedObservation = self.encoder(torch.from_numpy(observation).float().unsqueeze(0).to(self.device))   # Encode the initial observation using the encoder network to obtain a latent representation of the observation

            currentScore, stepCount, done = 0, 0, False
            while not done:
                recurrentState      = self.recurrentModel(recurrentState, latentState, action)  # Update the recurrent state based on the previous recurrent state, latent state, and the action taken
                latentState, _      = self.posteriorNet(torch.cat((recurrentState, encodedObservation.view(1, -1)), -1))    # Generate a latent state based on the posterior network and the updated recurrent state concatenated with the encoded observation
                action          = self.actor(torch.cat((recurrentState, latentState), -1))  # Generate an action based on the actor network using the concatenated recurrent and latent states
                actionNumpy     = action.cpu().numpy().reshape(-1)  # Convert the action tensor to a NumPy array for compatibility with the environment's step function

                nextObservation, reward, done = env.step(actionNumpy)   # Take a step in the environment using the generated action and receive the next observation, reward, and done flag indicating whether the episode has ended
                if not evaluation:
                    self.buffer.add(observation, actionNumpy, reward, nextObservation, done)    # Add the experience (observation, action, reward, next observation, done flag) to the replay buffer for training purposes

                encodedObservation = self.encoder(torch.from_numpy(nextObservation).float().unsqueeze(0).to(self.device))   # Encode the next observation using the encoder network to obtain a latent representation of the next observation
                observation = nextObservation   # Update the current observation to the next observation for the next iteration of the loop

                currentScore += reward
                stepCount += 1
                if done:
                    scores.append(currentScore)
                    if not evaluation:
                        self.totalEpisodes += 1
                        self.totalEnvSteps += stepCount

                    break
        return sum(scores)/numEpisodes if numEpisodes else None

    def saveCheckpoint(self, checkpointPath):
        if not checkpointPath.endswith('.pth'):
            checkpointPath += '.pth'

        checkpoint = {
            'encoder'               : self.encoder.state_dict(),
            'decoder'               : self.decoder.state_dict(),
            'recurrentModel'        : self.recurrentModel.state_dict(),
            'priorNet'              : self.priorNet.state_dict(),
            'posteriorNet'          : self.posteriorNet.state_dict(),
            'rewardPredictor'       : self.rewardPredictor.state_dict(),
            'actor'                 : self.actor.state_dict(),
            'critic'                : self.critic.state_dict(),
            'worldModelOptimizer'   : self.worldModelOptimizer.state_dict(),
            'criticOptimizer'       : self.criticOptimizer.state_dict(),
            'actorOptimizer'        : self.actorOptimizer.state_dict(),
            'totalEpisodes'         : self.totalEpisodes,
            'totalEnvSteps'         : self.totalEnvSteps,
            'totalGradientSteps'    : self.totalGradientSteps}
        if self.config.useContinuationPrediction:
            checkpoint['continuePredictor'] = self.continuePredictor.state_dict()
        torch.save(checkpoint, checkpointPath)

    def loadCheckpoint(self, checkpointPath):
        if not checkpointPath.endswith('.pth'):
            checkpointPath += '.pth'
        if not os.path.exists(checkpointPath):
            raise FileNotFoundError(f"Checkpoint file not found at: {checkpointPath}")

        checkpoint = torch.load(checkpointPath, map_location=self.device)
        self.encoder.load_state_dict(checkpoint['encoder'])
        self.decoder.load_state_dict(checkpoint['decoder'])
        self.recurrentModel.load_state_dict(checkpoint['recurrentModel'])
        self.priorNet.load_state_dict(checkpoint['priorNet'])
        self.posteriorNet.load_state_dict(checkpoint['posteriorNet'])
        self.rewardPredictor.load_state_dict(checkpoint['rewardPredictor'])
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.worldModelOptimizer.load_state_dict(checkpoint['worldModelOptimizer'])
        self.criticOptimizer.load_state_dict(checkpoint['criticOptimizer'])
        self.actorOptimizer.load_state_dict(checkpoint['actorOptimizer'])
        self.totalEpisodes = checkpoint['totalEpisodes']
        self.totalEnvSteps = checkpoint['totalEnvSteps']
        self.totalGradientSteps = checkpoint['totalGradientSteps']
        if self.config.useContinuationPrediction:
            self.continuePredictor.load_state_dict(checkpoint['continuePredictor'])
