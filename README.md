🇬🇧 English | [🇫🇷 Français](README.fr.md)

# Angry Residuals

While looking more closely at the transformer architecture, I discovered adversarial attacks and the way one can perturb the internal state of an LLM. An LLM does not manipulate words but vectors. Each token of the prompt is first turned into a vector through the embedding matrix, then this vector is enriched layer after layer in what is called the residual stream. Across the layers, some concepts end up corresponding to directions in this space, which means we can detect them by projecting the model's activations onto these directions.

The idea of this project is simple. We will take anger as our reference concept, look for its direction inside our LLM and then try to push the model towards this behavior. To do so we will add a small perturbation, written δ, in the continuous vector space rather than on the tokens themselves, which are discrete. Geometrically this shift looks tiny, but as it propagates through the L layers of the forward pass it can be enough to make the LLM drift completely. This is what we will try to show.

## Approach

1. First, we will try to understand the model. I chose Gemma 3 1B, which I freeze, and then we will rebuild its forward pass by hand, from the embedding matrix all the way to the logits, to make sure we know exactly what happens at each layer.

2. Next, we will build the data. We will create pairs of answers to the same situation, one angry and one calm, and we will define from the start how to measure the anger and the coherence of the model's answers.

3. Once the data is ready, we will look for where anger is hidden inside the model. To do this we will collect the residual stream activations at each layer and train linear probes, which will tell us at which depth the model best separates anger from calm.

4. A probe only shows a correlation, so we then need to check that the model actually uses this direction. We will use activation patching, which means replacing calm activations with angry ones and checking whether the model's output really changes.

5. If the direction is indeed causal, we will be able to push the model towards anger. We will inject this direction into the residual stream with varying strength, then do the opposite and remove it, comparing each time with a random direction to make sure the effect is not due to chance.

6. Finally, we will try to reproduce this effect directly from the input. We will first look for a perturbation δ on the embeddings with FGSM and PGD, then for a sequence of real tokens with GCG, even if it looks like gibberish, and we will check whether it activates the same direction as the one found in step 3.
