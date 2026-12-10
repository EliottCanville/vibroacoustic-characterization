# Caractérisation vibroacoustique d'une chaîne de traction asynchrone

**MLI ou hystérésis : quelle influence de la commande de l'onduleur sur les vibrations et le bruit d'un moteur ?**

Projet du cours *Monitoring* (3e année, Grenoble INP), réalisé par Clément Melkior, Eliott Canville, Kenzo Cusinato, Abdourahmane Mbaye et Quentin Dupayage.
Sujet et données : P. Granjon (Grenoble INP – Ense3).

| Document | Contenu |
|---|---|
| [`docs/rapport.pdf`](docs/rapport.pdf) | Rapport (format IEEE, 4 pages, en français) |
| [`docs/presentation.pdf`](docs/presentation.pdf) | Support de soutenance (23 diapositives, en anglais) |
| [`docs/sujet.pdf`](docs/sujet.pdf) | Énoncé du projet |
| [`notebooks/analyse_vibroacoustique.ipynb`](notebooks/analyse_vibroacoustique.ipynb) | Analyse commentée pas à pas, avec toutes les figures |

![Synthèse des résultats](docs/apercu.png)

## Le problème

Une machine asynchrone de 5 kW (2 paires de pôles) est alimentée par un onduleur et entraîne une génératrice à courant continu
chargée. La vitesse est asservie à 95 rad/s. L'onduleur est commandé soit en **MLI** (porteuse 5 kHz), soit par **hystérésis**.
Pour chaque cas, on dispose de 10 s de mesures à 25,6 kHz : un courant de phase, la vibration radiale du stator et le son.

Objectifs : comparer les deux stratégies, établir le lien physique entre courant et vibrations, et séparer la part
électromagnétique des vibrations et du bruit par filtrage optimal.

## Principaux résultats

| | MLI | Hystérésis |
|---|---|---|
| Fréquence électrique / glissement (mesurés) | 31,03 Hz / 1,5 % | 30,46 Hz / 0,7 % |
| Ondulation de courant | 0,7 A eff. à 5 kHz | 6,3 A eff., ≈ 0,9 kHz en moyenne |
| Vibration efficace | 1,78 m/s² | 3,40 m/s² (+5,6 dB) |
| Niveau sonore | 58,2 dB(A) | 67,9 dB(A) |
| Vibration expliquée par i² (Wiener, données de test) | **92 %** | 5 % |
| Son expliqué par i² | 51 % | 7 % |

- **Les efforts sont quadratiques en courant.** En MLI, le courant contient les raies f<sub>c</sub> ± 2f<sub>s</sub>, f<sub>c</sub> ± 4f<sub>s</sub>,
  alors que la vibration et le son contiennent f<sub>c</sub> ± f<sub>s</sub>, f<sub>c</sub> ± 3f<sub>s</sub>, f<sub>c</sub> ± 5f<sub>s</sub> : la parité change, comme
  le prévoit le modèle v ∝ i² (efforts de Maxwell).
- **En MLI, 92 % de la puissance vibratoire est d'origine électromagnétique** et provient surtout des raies de découpage
  (84 % de la vibration se situe entre 2 et 6 kHz). La raie à la fréquence de rotation (15,3 Hz) est mécanique.
- **L'hystérésis étudiée est nettement plus bruyante** (+9,7 dB(A)) : la bande d'hystérésis est large, donc l'ondulation de
  courant est forte et commute plus lentement que la MLI.
- **Avec l'hystérésis, i² d'une seule phase ne suffit plus** (5 % expliqués) : les trois phases commutent indépendamment, il
  faudrait une référence triphasée.

Le détail, les limites et les perspectives sont dans le rapport et le notebook.

## Reproduire l'analyse

Python ≥ 3.10.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python src/make_figures.py       # figures/fr, figures/en et results/results.json (≈ 10 s)
jupyter lab notebooks/analyse_vibroacoustique.ipynb
```

`make_figures.py` régénère toutes les figures du rapport (français) et de la présentation (anglais), ainsi que
`results/results.json`, qui contient chaque valeur numérique citée dans les documents.

## Organisation du dépôt

```
data/
  pwm.mat, hyst.mat         mesures (fs, i, v, s) pour chaque stratégie
docs/                       rapport, présentation, énoncé, aperçu
notebooks/                  analyse commentée (exécutée)
src/
  vibroacoustics.py         chargement, DSP, cohérence, enveloppe de Hilbert,
                            filtre de Wiener RIF causal, indicateurs (dB(A)…)
  make_figures.py           calculs + figures FR/EN + results.json
requirements.txt
```

Variables des fichiers `.mat` : `fs` (25 600 Hz), `ipwm`/`ihyst` (courant de phase, A), `vpwm`/`vhyst` (vibration radiale),
`spwm`/`shyst` (son). Les unités de la vibration et du son ne sont pas précisées dans l'énoncé ; elles sont supposées en m/s² et en Pa.

## Méthode en bref

1. **Fréquences mesurées sur les signaux** (fondamental du courant, raie de rotation) plutôt que déduites de la consigne : le
   glissement rend f<sub>s</sub> supérieure à p·f<sub>r</sub>.
2. **Densités spectrales de Welch** (Hann, 8192 points, 50 %, résolution 3,1 Hz) et **cohérence** entre i² et la vibration.
3. **Enveloppe de Hilbert** |i<sub>a</sub>|² comparée à i² comme référence.
4. **Filtre de Wiener RIF causal** (2048 coefficients, équations de Wiener-Hopf, comme la fonction `rdbstc.m` fournie avec le
   sujet) : appris sur les 5 premières secondes, évalué sur les 5 dernières. Part expliquée η = 1 − E[r²]/E[v²].

## Licence

Le code (`src/`, `notebooks/`) est distribué sous licence [MIT](LICENSE). Les données (`data/`) et l'énoncé (`docs/sujet.pdf`)
appartiennent à leur auteur (P. Granjon, Grenoble INP – Ense3) et ne sont pas couverts par cette licence.
