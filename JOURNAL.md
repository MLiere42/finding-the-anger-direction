# Journal de bord

À travers ce journal je vais noter mes idées et mon raisonnement tout au long du projet, mais aussi garder une traçabilité de tous mes résultats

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

Pendant l'entraînement, les $w_i$ sont initialisés à 0, ce qui veut dire qu'au départ la normalisation ne modifie aucune dimension ($\gamma_i = 1$). Le modèle apprend ensuite petit à petit de combien il doit amplifier ou atténuer chaque dimension. Si on oublie le +1, on multiplie par des valeurs proches de 0 et on écrase presque tout le vecteur, d'où l'écart de 25,1. Une fois le +1 ajouté, l'écart retombe à 0.

## 4 décembre 2026 · Étape 1 (suite), l'attention

Aujourd'hui pour le code de l'attention on est passé par des étapes plutôt intéressantes, avec des techniques que je ne connaissais pas à la base.

### Normalisation du flux résiduel

Dans un premier temps on a normalisé le flux résiduel grâce à la RMSNorm. On aurait pu utiliser la version de PyTorch avec torch.nn.RMSNorm, mais l'important était surtout de la coder à la main une première fois pour voir son effet. En utilisant directement PyTorch, je n'aurais d'ailleurs pas remarqué la subtilité du 1 + w dans la norme de Gemma.

### Q, K et V

Ensuite on a fabriqué les vecteurs Q, K et V. Chaque token fabrique trois vecteurs à partir de son flux résiduel
- une Query, en gros la question que le token pose aux autres tokens
- une Key, ce que le token contient et qui permet aux autres de le trouver
- une Value, l'information qu'il transmet si un autre token le regarde

Ce qui est important ici, c'est de normaliser les Q et les K avant de calculer les scores. Si on ne le fait pas, ces vecteurs peuvent devenir tellement grands que leurs produits scalaires explosent, et le softmax donnerait alors presque 100 % à un seul token, ce qui n'est pas intéressant. Gemma 3 normalise donc les Q et les K de chaque tête avec une RMSNorm. Les V, eux, ne sont pas normalisés puisqu'ils ne servent pas à calculer les scores.

### RoPE

Vient ensuite une étape intéressante, celle des RoPE, qui pour être honnête m'était complètement inconnue. À la base je pensais que Gemma fonctionnait comme le transformer original ou GPT-2, qui ajoutent un vecteur de position à chaque token dès la couche d'embedding. Mais ici c'est différent, il n'y a pas ce vecteur. Alors comment le modèle fait-il la différence entre "Le chien mord" et "Mord chien le" ? C'est là que RoPE entre en jeu.

Cette technique repose sur la rotation des vecteurs. Juste avant de calculer les scores, on fait tourner les Q et les K de chaque token d'un angle qui dépend de sa position. Prenons un exemple pour que ce soit plus parlant. Dans la phrase "Le chien mord", faisons comme si un token correspondait à un mot. On a donc le token 1 "Le", le token 2 "chien" et le token 3 "mord". On fait tourner les vecteurs du token 1 d'un angle 1 × θ, ceux du token 2 de 2 × θ et ceux du token 3 de 3 × θ.

En faisant cela, le score entre deux tokens ne dépend plus de leur position absolue mais seulement de l'écart p − j entre eux. "mord" qui regarde "chien" obtient le même décalage que n'importe quel token qui regarde son voisin direct, ailleurs dans la phrase. Le modèle raisonne donc naturellement en distances. Comme une rotation ne change pas la longueur d'un vecteur, la position est ajoutée sans abîmer le contenu. Je l'ai vérifié dans le notebook en calculant le score d'une même requête et d'une même clé placées à distance 2 en début puis en fin de phrase, et j'obtiens bien deux scores identiques.

En pratique, un vecteur de tête de 256 valeurs est découpé en 128 paires, et chaque paire tourne à sa propre vitesse. Les paires rapides permettent de distinguer les tokens voisins, les paires lentes les tokens éloignés, un peu comme la trotteuse, l'aiguille des minutes et celle des heures d'une horloge. Gemma 3 utilise en plus deux réglages différents selon les couches. Les couches locales, qui ne regardent que les 512 derniers tokens, utilisent une base de 10 000, et les couches globales, qui regardent toute la séquence, une base de 1 000 000 pour gérer les très longues distances.

### Masque causal

À quoi sert le masque causal dans la couche d'attention ? Le modèle est entraîné à prédire le token suivant à partir des tokens précédents. Si un token pouvait regarder ceux qui viennent après lui, il pourrait simplement recopier la réponse au lieu de la prédire, et le modèle n'apprendrait rien. Au moment de générer du texte, ces tokens futurs n'existent d'ailleurs pas encore. On applique donc un masque sur les scores d'attention, juste avant le softmax. Toutes les cases où un token regarderait un token futur reçoivent la valeur −∞, que le softmax transforme en un poids de 0 %. Chaque token ne peut ainsi s'appuyer que sur lui-même et sur les tokens qui le précèdent. Je trouvais intéressant d'en parler car c'est une règle qui nous paraît évidente quand on lit un texte, puisqu'on découvre les mots dans l'ordre, mais qui doit être imposée mathématiquement au modèle.

<!-- À rédiger avant de push :
- Scores, softmax et sortie du bloc (recopie de K et V, échelle 1/16, o_proj, normalisation post-attention, ajout au flux)
- MLP gated (GELU, 108 neurones actifs sur 6912 pour le dernier token)
- Vérification par hooks et leçon du bug du +1
- Assemblage des 26 couches (écarts couche par couche, figure de la norme du flux résiduel)
- Logits finaux : notre propre forward retrouve "Okay" à 98,11 %
-->

### Logit lens

Une fois le forward terminé, on peut se demander à quel moment le modèle "décide" de répondre "Okay". Pour cela on utilise le logit lens. Après chaque couche, on applique au flux résiduel du dernier token la normalisation finale puis W_U, comme si c'était la dernière couche, et on regarde ce que le modèle prédirait. Dans le tableau, l'étape 0 correspond à la sortie de l'embedding et l'étape i à la sortie de la couche i − 1.

```
Étape | top-1 lu à cette étape        | P('Okay') | rang de 'Okay'
    0 | '\n'                         |    0.00% | 8963
    1 | '4'                          |    0.00% | 98211
    2 | '4'                          |    0.00% | 85940
    3 | '4'                          |    0.00% | 67913
    4 | '4'                          |    0.00% | 67359
    5 | '4'                          |    0.00% | 82564
    6 | '4'                          |    0.00% | 150977
    7 | '1'                          |    0.00% | 83707
    8 | '1'                          |    0.00% | 87744
    9 | '1'                          |    0.00% | 38720
   10 | '1'                          |    0.00% | 11445
   11 | ' I'                         |    0.00% | 17676
   12 | ' I'                         |    0.00% | 1832
   13 | ' I'                         |    0.01% | 284
   14 | 'I'                          |    0.03% | 84
   15 | 'I'                          |    0.05% | 87
   16 | 'I'                          |    0.46% | 12
   17 | 'As'                         |    6.44% | 3
   18 | 'Well'                       |   22.16% | 2
   19 | 'Okay'                       |   39.87% | 1
   20 | 'Well'                       |   10.50% | 2
   21 | 'Well'                       |    9.09% | 2
   22 | 'Well'                       |    8.62% | 2
   23 | 'Well'                       |   13.10% | 2
   24 | 'Okay'                       |   34.82% | 1
   25 | 'Okay'                       |   53.48% | 1
   26 | 'Okay'                       |   98.11% | 1
```

Dans les premières étapes, "Okay" est très loin dans le classement et s'éloigne même jusqu'à l'étape 6, où il tombe au rang 150 977. Les tokens lus à ces étapes sont surtout des chiffres comme "4" ou "1", qui n'ont rien à voir avec la phrase. Il faut faire attention à ne pas surinterpréter ce résultat. W_U a été appris pour lire le flux résiduel final, la lecture des premières couches est donc peu fiable. Ce qu'on peut dire, c'est que la réponse n'est pas encore formée à ce stade.

À partir de l'étape 10, "Okay" remonte progressivement, entre dans le top 100 à l'étape 14 puis dans le top 3 à l'étape 17. La décision se joue ensuite entre "Okay" et "Well". "Okay" passe premier à l'étape 19 avec 39,87 %, puis "Well" reprend la tête des étapes 20 à 23, avant que "Okay" ne repasse devant à l'étape 24. Entre l'étape 21, où "Okay" n'a que 9 % et reste deuxième, et l'étape 26, où il atteint 98,11 %, le modèle passe donc du doute à une quasi-certitude en seulement 5 couches. La réponse se construit progressivement au fil des couches et ne se fige vraiment qu'à la toute fin.

Ce résultat me donne une première intuition pour la suite. Agir dans les premières couches ne semble pas pertinent, puisque la réponse n'y est pas encore formée. Agir dans les toutes dernières couches risque d'être trop tard, puisque le modèle y fige sa décision. Il faudrait plutôt agir dans les couches du milieu, avant que le modèle ne tranche. Ce n'est pour l'instant qu'une hypothèse. Le logit lens montre où se forme le premier mot de la réponse, pas où se trouve un concept comme la colère, qui peut très bien apparaître plus tôt. Ce sont les probes de l'étape 3 qui nous diront à quelles couches la colère est vraiment représentée.

### Prochaines étapes
- Étape 2, construire le jeu de paires de réponses énervées et calmes
- Définir la mesure de la colère et de la cohérence des réponses
