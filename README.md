# L'optimisation avec les réseaux de neurones : application

Cette application Streamlit accompagne « L'optimisation avec les réseaux de neurones » (M2). Elle s'utilise avec la fiche étudiant, qui contient les questions.

Dans chaque onglet :

- un schéma montre le neurone ou le réseau utilisé ;
- le programme Python est affiché en entier : c'est exactement lui qui produit les résultats ;
- ce qu'affiche le programme apparaît sous les réglages, à côté de la figure ;
- quand on change un réglage, le programme change aussi, et un tableau au-dessus du programme indique les lignes modifiées (numéro de ligne, avant, maintenant) ;
- chaque programme peut être téléchargé pour être exécuté ailleurs.

## Installation et lancement

Il faut Python 3.10 ou plus récent.

```
pip install -r requirements.txt
python -m streamlit run app_cours_optimisation.py
```

Sous Windows, la commande `streamlit` seule est souvent introuvable : la forme `python -m streamlit run ...` fonctionne partout.

L'application s'ouvre dans le navigateur, à l'adresse http://localhost:8501.

## Les parties

| Onglet | Notion | Ce qu'on manipule |
| --- | --- | --- |
| 1. Perceptron | perceptron linéaire et affine, exemple homme / femme | poids, biais, Heaviside ou sigmoïde |
| 2. Séparation linéaire | OU, ET, OU exclusif | un perceptron sur les quatre points ; le OU exclusif à deux couches |
| 3. Réseaux | réseau à deux couches, ensembles réalisables | calcul de F(4, 7) ; polygones convexes, union, intersection, différence |
| 4. Approximation universelle | créneaux, escaliers | nombre de sous-intervalles, marche ou sigmoïde |
| 5. Descente de gradient | exemple rouge / bleu | point de départ, pas δ, nombre d'itérations |
| 6. Lots | descente classique, par mini-lots, stochastique | taille des lots, époques, pas, mélange, normalisation |
| 7. Moment et pas | moment, Nesterov, décroissance du pas | double puits (minimum local), ravin, courbe du pas |
| 8. Sous- et sur-apprentissage | approcher une fonction avec un réseau | nombre de points, bruit, neurones, époques, batch_size, pas |

## Deux versions

| Fichier | Programmes affichés | Installation |
| --- | --- | --- |
| `app_cours_optimisation.py` | NumPy seul : chaque calcul (gradient, rétropropagation, mise à jour) est écrit à la main | `pip install -r requirements.txt` |
| `app_cours_optimisation_pytorch.py` | PyTorch : `nn.Linear`, `nn.Sequential`, `nn.MSELoss`, `torch.optim.SGD`, `DataLoader`, `.backward()` | `pip install -r requirements.txt` |

Les deux versions ont les mêmes onglets, les mêmes réglages et les mêmes schémas. Dans la version PyTorch, les réseaux des onglets 1 à 4 sont construits avec `nn.Sequential` et leurs poids sont fixés à la main ; à partir de l'onglet 5, ils sont appris avec `torch.optim.SGD`. Pour lancer la version PyTorch :

```
python -m streamlit run app_cours_optimisation_pytorch.py
```

PyTorch est un gros téléchargement (plusieurs centaines de Mo). Si son installation échoue, vérifiez votre version de Python avec `python --version` : PyTorch ne fournit pas toujours de version pour la toute dernière version de Python.

Dans la version PyTorch, l'onglet 8 met quelques secondes à calculer : les réglages longs (beaucoup d'époques, petits lots) sont limités à 20 000 mises à jour des poids.

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `app_cours_optimisation.py` | l'application, version NumPy |
| `app_cours_optimisation_pytorch.py` | l'application, version PyTorch |
| `requirements.txt` | les bibliothèques à installer (dont PyTorch, pour la version PyTorch) |
| `README.md` | ce mode d'emploi |
