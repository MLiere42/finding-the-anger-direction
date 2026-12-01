[🇬🇧 English](README.md) | 🇫🇷 Français

# Angry Residuals

En m'intéressant de plus près à l'architecture des transformers, j'ai découvert les attaques adversariales et la manière dont on peut perturber l'état interne d'un LLM. Un LLM ne manipule pas des mots mais des vecteurs. Chaque token du prompt est d'abord transformé en vecteur grâce à la matrice d'embedding, puis ce vecteur est enrichi couche après couche dans ce qu'on appelle le flux résiduel. Au fil des couches, certains concepts finissent par correspondre à des directions dans cet espace, ce qui veut dire qu'on peut les repérer en projetant les activations du modèle sur ces directions.

L'idée de ce projet est simple. Nous allons prendre la colère comme concept de référence, chercher sa direction dans notre LLM puis essayer de pousser le modèle vers ce comportement. Pour cela nous allons ajouter une petite perturbation, que l'on notera δ, dans l'espace continu des vecteurs plutôt que sur les tokens eux-mêmes qui sont discrets. Géométriquement ce décalage paraît minime, mais en se propageant à travers les L couches du forward il peut suffire à faire complètement dériver le LLM. C'est ce que nous allons tenter de montrer.

## Démarche

1. Dans un premier temps on va essayer de comprendre le modèle. J'ai choisi Gemma 3 1B, que je fige, puis nous allons refaire son forward à la main, donc de la matrice d'embedding jusqu'aux logits, pour vérifier que nous savons exactement ce qui se passe à chaque couche.
   
2. Nous allons ensuite construire les données. Nous allons créer des paires de réponses à une même situation, l'une énervée et l'autre calme, et on va fixer dès le départ comment mesurer la colère et la cohérence des réponses du modèle.
   
3. Une fois les données prêtes, on va chercher où se cache la colère dans le modèle. Pour ça nous allons récupérer les activations du flux résiduel à chaque couche et entraîner des probes linéaires, ce qui va nous permettre de savoir à quelle profondeur le modèle fait le mieux la différence entre la colère et le calme.
   
4. Un probe ne montre qu'une corrélation, donc il faut ensuite vérifier que le modèle se sert vraiment de cette direction. Nous allons utiliser l'activation patching, c'est-à-dire remplacer des activations calmes par des activations énervées et regarder si la sortie du modèle change réellement.
   
5. Si la direction est bien causale, on va pouvoir pousser le modèle vers la colère. Nous allons injecter cette direction dans le flux résiduel avec une intensité variable, puis à l'inverse la retirer, en comparant à chaque fois avec une direction aléatoire pour être sûr que l'effet ne vient pas du hasard.
   
6. Pour finir, on va essayer de retrouver cet effet directement depuis l'entrée. Nous allons d'abord chercher une perturbation δ sur les embeddings avec FGSM et PGD, puis une suite de vrais tokens avec GCG, même si elle ressemble à du charabia, et on vérifiera si elle active la même direction que celle trouvée à l'étape 3.


## Utilisation de l'IA

Aujourd'hui l'IA est présente dans presque tous les projets, c'est pour cela que je préfère être transparent et lui dédier une partie de ce README. Le but de ce projet est avant tout d'apprendre et d'avoir une vraie démarche de recherche et d'expérimentation, donc l'IA est utilisée comme un accompagnateur et pas comme un exécutant.

J'ai utilisé un LLM pour m'aider à structurer les étapes du projet et à reformuler ce README. Les expériences, les analyses et les conclusions sont les miennes. Pour le code, je m'appuie sur un LLM quand je ne connais pas une fonction ou une bibliothèque, ce qui me permet aussi d'apprendre à utiliser ces frameworks. Je m'en sers enfin pour relire ma démarche et repérer d'éventuelles erreurs, tout en gardant un regard critique sur ses réponses.

L'objectif reste de mener ce projet de bout en bout et de pouvoir expliquer chaque choix qui y a été fait.
