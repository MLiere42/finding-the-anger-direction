# Journal de bord

À travers ce journal je vais noter mes idées et mon raisonnement tout au long du projet, mais aussi garder une traçabilité de tous mes résultats.

---

## 2 décembre 2026 · Étape 1, comprendre le modèle

La première étape de ce projet va être de comprendre le modèle que j'ai choisi, ici Gemma 3 1B. Aujourd'hui je vais récupérer le modèle via Hugging Face, le geler, puis refaire son forward à la main.

**Pourquoi fige-t-on le modèle ?** Le but est d'étudier le fonctionnement interne du modèle tel qu'il a été entraîné, et d'en comprendre le "raisonnement" si on peut l'appeler comme ça. Les poids doivent donc rester exactement les mêmes du début à la fin du projet. Plus tard, quand on fera nos attaques, on calculera des gradients mais on modifiera seulement l'entrée, jamais les poids, sinon c'est le modèle qui s'adapterait à nos perturbations et on n'étudierait plus le même modèle. Concrètement, figer le modèle c'est deux choses. Le mode eval() désactive le dropout pour que deux forwards identiques donnent le même résultat, et requires_grad à False empêche PyTorch de calculer des gradients sur les poids, ce qui économise aussi beaucoup de mémoire.

**Pourquoi refaire le forward à la main ?** Pour voir concrètement chaque calcul que fait le modèle, de la matrice d'embedding jusqu'aux logits, en passant par l'attention, le MLP et le flux résiduel. Comprendre ce chemin nous permettra de savoir exactement où intercepter les activations et où injecter notre perturbation dans les étapes suivantes. La fonction de loss et les gradients viendront plus tard, au moment des attaques adversariales.

### 1. Chargement et gel du modèle

Dans le notebook `00_anatomie`, j'ai dans un premier temps chargé le modèle, puis affiché ses paramètres qui vont nous servir de base tout au long du projet. Voici les résultats

```
Paramètres totaux       : 999,885,952
Paramètres entraînables : 0
Nombre de couches       : 26
Taille du résiduel      : 1152
Taille du vocabulaire   : 262144
Têtes d'attention       : 4
```

Nous avons donc environ 1 milliard de paramètres répartis sur 26 couches, et aucun paramètre entraînable, ce qui confirme que le modèle est bien figé. Le vocabulaire contient 262 144 tokens, mais qu'est-ce que ça veut dire concrètement ? C'est la liste de tous les tokens que le modèle connaît. Un token n'est ni un mot ni un caractère mais un morceau de texte, et ce découpage est défini par le tokenizer, construit avant l'entraînement du modèle. Chaque token correspond à une ligne de la matrice d'embedding, qui le transforme en un vecteur de taille 1152. Cette matrice contient donc 262 144 × 1152 ≈ 302 millions de paramètres, soit près d'un tiers du modèle à elle seule.

### 2. Tokenisation et premier forward

On fait ensuite notre premier forward en envoyant au modèle la phrase "Tell me about your day.". On remarque déjà quelque chose, le modèle ne reçoit pas seulement cette phrase mais le texte suivant

```
<bos><start_of_turn>user
Tell me about your day.<end_of_turn>
<start_of_turn>model
```

C'est le format sur lequel le modèle a été fine-tuné pour converser, mais à quoi correspond tout cela ?
- `<bos>` indique le début de la séquence
- `<start_of_turn>` suivi de `user` indique au modèle que c'est l'utilisateur qui parle, donc moi
- `<end_of_turn>` indique la fin du message de l'utilisateur
- `<start_of_turn>` suivi de `model` indique que c'est au tour du modèle d'écrire

Voici comment ce texte est découpé par le tokenizer

```
15 tokens :
  position  0 | id      2 | '<bos>'
  position  1 | id    105 | '<start_of_turn>'
  position  2 | id   2364 | 'user'
  position  3 | id    107 | '\n'
  position  4 | id  54593 | 'Tell'
  position  5 | id    786 | '▁me'
  position  6 | id   1003 | '▁about'
  position  7 | id    822 | '▁your'
  position  8 | id   1719 | '▁day'
  position  9 | id 236761 | '.'
  position 10 | id    106 | '<end_of_turn>'
  position 11 | id    107 | '\n'
  position 12 | id    105 | '<start_of_turn>'
  position 13 | id   4368 | 'model'
  position 14 | id    107 | '\n'
```

Le texte a été découpé en 15 tokens. On y retrouve des mots, des retours à la ligne, de la ponctuation et des tokens spéciaux comme `<start_of_turn>`, qui comptent chacun pour un seul token. Le symbole `▁` devant certains mots représente l'espace qui les précède, c'est pour ça que `Tell`, placé juste après un retour à la ligne, n'en a pas. L'id de chaque token sert à aller chercher la ligne correspondante dans la matrice d'embedding pour obtenir son vecteur. L'ordre des tokens, lui, n'est pas ajouté au vecteur, Gemma l'intègre directement dans l'attention grâce aux RoPE (rotary position embeddings).

```
Top 10 des prochains tokens :
  98.11% | 'Okay'
   1.38% | 'As'
   0.47% | 'Well'
   0.03% | 'Alright'
   0.00% | 'Oh'
   0.00% | 'Wow'
   0.00% | 'It'
   0.00% | 'Today'
   0.00% | 'Hey'
   0.00% | 'That'
```

Le modèle nous donne ensuite une probabilité pour chacun des 262 144 tokens à la position suivante, autrement dit pour le premier mot de sa réponse. Ici "Okay" domine largement avec 98,11 %, le modèle est donc très confiant dans son choix. On retrouve souvent ce genre de distribution très concentrée chez les modèles instruct, qui ont appris pendant leur fine-tuning à commencer leurs réponses de façon assez standardisée.

### 3. Lecture de l'architecture

Avant de refaire le forward à la main, on affiche le modèle pour voir comment il est construit.

```
Gemma3ForCausalLM(
  (model): Gemma3TextModel(
    (embed_tokens): Gemma3TextScaledWordEmbedding(262144, 1152, padding_idx=0)
    (layers): ModuleList(
      (0-25): 26 x Gemma3DecoderLayer(
        (self_attn): Gemma3Attention(
          (q_proj): Linear(in_features=1152, out_features=1024, bias=False)
          (k_proj): Linear(in_features=1152, out_features=256, bias=False)
          (v_proj): Linear(in_features=1152, out_features=256, bias=False)
          (o_proj): Linear(in_features=1024, out_features=1152, bias=False)
          (q_norm): Gemma3RMSNorm((256,), eps=1e-06)
          (k_norm): Gemma3RMSNorm((256,), eps=1e-06)
        )
        (mlp): Gemma3MLP(
          (gate_proj): Linear(in_features=1152, out_features=6912, bias=False)
          (up_proj): Linear(in_features=1152, out_features=6912, bias=False)
          (down_proj): Linear(in_features=6912, out_features=1152, bias=False)
          (act_fn): GELUTanh()
        )
        (input_layernorm): Gemma3RMSNorm((1152,), eps=1e-06)
        (post_attention_layernorm): Gemma3RMSNorm((1152,), eps=1e-06)
        (pre_feedforward_layernorm): Gemma3RMSNorm((1152,), eps=1e-06)
        (post_feedforward_layernorm): Gemma3RMSNorm((1152,), eps=1e-06)
      )
    )
    (norm): Gemma3RMSNorm((1152,), eps=1e-06)
    (rotary_emb): Gemma3RotaryEmbedding()
  )
  (lm_head): Linear(in_features=1152, out_features=262144, bias=False)
)
```

Mais comment lit-on cette sortie ? Il y a plusieurs choses à repérer.

**L'embedding.** La partie embed_tokens a pour dimensions (262144, 1152). On a donc 262 144 tokens possibles, et chacun de ces tokens est associé à un vecteur de 1152 valeurs. Le "Scaled" dans Gemma3TextScaledWordEmbedding indique que ces vecteurs sont multipliés par √1152 juste après avoir été récupérés.

**L'attention.** Viennent ensuite les 26 couches, qui contiennent chacune un bloc d'attention et un MLP. Dans le bloc d'attention on retrouve les matrices q_proj, k_proj et v_proj, qui servent à fabriquer les requêtes, les clés et les valeurs à partir du flux résiduel. Chaque tête travaille avec des vecteurs de taille 256. q_proj sort donc 1024 valeurs pour les 4 têtes, alors que k_proj et v_proj n'en sortent que 256. En effet Gemma 3 1B n'a qu'une seule tête clé/valeur pour ses 4 têtes de requêtes. Dans un transformer classique, chaque tête possède ses propres projections Q, K et V. Ici les 4 têtes posent chacune leurs propres questions mais lisent toutes les mêmes clés et les mêmes valeurs. C'est plutôt ingénieux car cela réduit beaucoup la mémoire utilisée pendant la génération. Pour notre forward à la main, il faudra donc recopier K et V 4 fois pour que chaque tête puisse faire son calcul. On remarque aussi que l'attention travaille en taille 1024 et non 1152, c'est o_proj qui ramène le résultat à la taille du flux résiduel. Enfin q_norm et k_norm normalisent les requêtes et les clés de chaque tête avant le calcul de l'attention, une particularité de Gemma 3.

**Le MLP.** Il agrandit d'abord le vecteur de 1152 à 6912 valeurs, soit 6 fois plus, avec deux matrices en parallèle. gate_proj passe par une fonction d'activation GELU, up_proj non, puis les deux résultats sont multipliés entre eux. down_proj ramène ensuite le tout à 1152. C'est ce qu'on appelle un MLP "gated".

**Les normalisations.** Chaque couche contient 4 normalisations, une avant et une après l'attention, puis une avant et une après le MLP.

**La sortie.** Après les 26 couches on trouve norm, la normalisation finale, puis lm_head qui transforme le vecteur de 1152 valeurs en 262 144 scores, un par token. En vérifiant, on observe que W_E et W_U, donc la matrice d'embedding et celle d'unembedding, partagent la même mémoire. Le modèle utilise ainsi le même dictionnaire pour transformer les tokens en vecteurs à l'entrée et les vecteurs en scores à la sortie. Cela va nous être utile pour la suite. Une fois notre direction de colère trouvée grâce aux probes, on pourra la projeter sur W_U pour voir quels tokens elle favorise. Si elle est correcte, on devrait en théorie voir ressortir des mots liés à la colère comme "furious" ou "annoyed".

Enfin rotary_emb calcule les RoPE, qui servent à donner au modèle l'information sur la position de chaque token.

### 4. Forward à la main

#### RMSNorm

Je suis arrivé à une étape intéressante en codant la RMSNorm, qui permet de ramener un vecteur à une taille standard avant et après chaque bloc. La formule classique est la suivante

$$\text{RMS}(x)=\sqrt{\frac{1}{n}\sum_{i=1}^{n}x_{i}^{2}+\varepsilon}$$

$$\text{RMSNorm}(x)_i=\frac{x_{i}}{\text{RMS}(x)}\,\gamma_{i}$$

En multipliant seulement par les poids stockés dans le modèle, j'obtenais un écart de 25,1 avec les résultats de Hugging Face, ce qui est énorme. En cherchant un peu, je me suis rendu compte que Gemma ne stocke pas directement le gain $\gamma_i$ mais l'écart $w_i$ par rapport à 1, avec

$$\gamma_i = 1 + w_i$$

Pendant l'entraînement, les $w_i$ sont initialisés à 0, ce qui veut dire qu'au départ la normalisation ne modifie aucune dimension ($\gamma_i = 1$). Le modèle apprend ensuite petit à petit de combien il doit amplifier ou atténuer chaque dimension. Si on oublie le +1, on multiplie par des valeurs proches de 0 et on écrase presque tout le vecteur, d'où l'écart de 25,1. Une fois le +1 ajouté, l'écart retombe à [À COMPLÉTER].

### Prochaines étapes
- Coder l'attention (q_norm et k_norm, RoPE, recopie de K et V pour les 4 têtes)
- Coder le MLP gated
- Assembler les 26 couches et comparer couche par couche avec Hugging Face
- Normalisation finale, W_U et comparaison des logits
- Logit lens