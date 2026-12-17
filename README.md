# Simulateur probabiliste des économies africaines

> **Formulation du projet.** Un outil de prévision probabiliste qui estime, pour chaque pays africain, la **distribution des évolutions économiques possibles** (croissance, inflation, dette, change, balance courante) à horizon 1 à 5 ans. Il combine les données macroéconomiques, le contexte géopolitique, la dépendance aux ressources rares et les anticipations des agents. Ses intervalles de confiance à 90 % sont **calibrés et vérifiés** par des tests sur le passé (backtesting).

---

## 1. Problème adressé

Les prévisions sur l'Afrique (FMI, Banque mondiale, BAD) donnent en général **un seul chiffre** par pays et par an. Elles ont deux limites :

- **Elles ignorent l'incertitude.** Un pays exportateur de cobalt sous tension politique n'a pas le même risque qu'une économie diversifiée et stable, même si leur croissance prévue est identique.
- **Elles intègrent mal les chocs propres au continent** : coups d'État, conflits, chutes des prix des matières premières, sécheresses, crises de dette, sanctions régionales (CEDEAO, UEMOA, CEMAC).

Le projet répond à la question : *« Quelle est la probabilité que l'économie du pays X évolue de telle manière, et quels facteurs font varier cette probabilité ? »*

## 2. Reformuler l'objectif des « 90 % »

L'objectif « prédire à 90 % » doit être formulé avec précision, sinon il est irréaliste et impossible à vérifier.

| Formulation | Réaliste ? | Pourquoi |
|---|---|---|
| « Le modèle a raison 90 % du temps sur le chiffre exact du PIB » | ❌ Non | Même le FMI se trompe souvent de plusieurs points de croissance en Afrique : données révisées, secteur informel important, chocs imprévisibles. |
| « Le modèle prédit la tendance (hausse/baisse) dans 90 % des cas » | ⚠️ Difficile | C'est possible à 1 an pour certaines variables, mais pas de manière générale. |
| **« Les intervalles de confiance à 90 % du modèle contiennent la valeur réelle dans 90 % des cas »** | ✅ **Oui** | C'est la **calibration**. Elle est mesurable, vérifiable et constitue la norme scientifique. |

**Objectif retenu :** produire des prévisions probabilistes **calibrées à 90 %**. Le second objectif est d'être **plus précis** que deux références :
1. le modèle naïf (« l'an prochain ressemble à cette année ») ;
2. les prévisions du FMI (*World Economic Outlook*).

## 3. Périmètre

- **Pays :** les 54 pays africains, en commençant par un **MVP de 5 à 8 pays pilotes** aux profils variés. Exemple : Côte d'Ivoire (diversifiée, UEMOA), Burkina Faso (or, instabilité sécuritaire), Nigeria (pétrole, change flottant), RDC (cobalt, cuivre), Afrique du Sud (platine, économie avancée), Éthiopie (dette, conflit), Maroc (phosphates), Guinée (bauxite).
- **Horizons :** trimestriel (*nowcasting*), 1 an, 3 ans, 5 ans.
- **Variables prédites :**
  - croissance du PIB réel ;
  - inflation ;
  - solde budgétaire et dette publique (% du PIB) ;
  - taux de change ;
  - balance courante et réserves de change ;
  - probabilité d'événements extrêmes : récession, crise de dette, dévaluation, hyperinflation.

## 4. Les trois piliers de données

### 4.1 Macroéconomie
| Source | Contenu |
|---|---|
| Banque mondiale – *World Development Indicators* | PIB, population, commerce, dette |
| FMI – *WEO*, *IFS*, *DSA* | Séries macro, prévisions officielles (référence à battre), analyses de viabilité de la dette |
| Banque africaine de développement (BAD) | Perspectives économiques en Afrique |
| BCEAO, BEAC, banques centrales nationales | Monnaie, crédit, taux directeurs |
| Instituts nationaux de statistique | Comptes nationaux, prix à la consommation |
| UN Comtrade / CNUCED | Structure des exportations et importations |

### 4.2 Contexte géopolitique et institutionnel
| Source | Contenu |
|---|---|
| ACLED, UCDP | Conflits et violences géolocalisés (données mensuelles) |
| V-Dem, Worldwide Governance Indicators | Qualité des institutions, démocratie, corruption |
| Bases de données des coups d'État (Powell & Thyne) | Historique des coups d'État et des tentatives |
| GDELT | Tonalité de l'actualité, tensions diplomatiques (presque en temps réel) |
| Calendriers électoraux, sanctions CEDEAO/UA, accords (ZLECAf, AES) | Événements programmés et chocs régionaux |
| Données climatiques (FAO, CHIRPS, EM-DAT) | Sécheresses, inondations, rendements agricoles |

### 4.3 Ressources rares et matières premières
| Ressource | Pays clés (exemples) |
|---|---|
| Cobalt, cuivre, coltan | RDC, Zambie |
| Lithium | Zimbabwe, Mali, Namibie |
| Manganèse | Gabon, Afrique du Sud |
| Platine, palladium | Afrique du Sud, Zimbabwe |
| Graphite | Mozambique, Madagascar, Tanzanie |
| Bauxite | Guinée |
| Uranium | Niger, Namibie |
| Terres rares | Malawi, Burundi, Afrique du Sud |
| Or, pétrole, gaz | Ghana, Burkina Faso, Mali, Nigeria, Angola, Algérie, Sénégal… |

Sources : USGS *Mineral Commodity Summaries*, ITIE (EITI), Banque mondiale *Pink Sheet* (prix mensuels), AIE (demande liée à la transition énergétique).

**Indicateurs construits :**
- **dépendance** : part des ressources dans les exportations et les recettes fiscales ;
- **exposition au prix** : sensibilité du PIB et du budget à une variation de 10 % du prix de chaque matière ;
- **criticité stratégique** : part du pays dans l'offre mondiale et intérêt des grandes puissances (Chine, UE, États-Unis, Russie, pays du Golfe).

## 5. Méthodologie : anticipations et lois de probabilité

### 5.1 Intégrer les anticipations
- **Anticipations de marché** : prix à terme des matières premières, *spreads* des eurobonds africains, CDS souverains, taux de change parallèles.
- **Anticipations institutionnelles** : consensus FMI, BAD et agences de notation (Moody's, S&P, Fitch).
- **Anticipations des agents** : enquêtes de conjoncture, inflation anticipée.
- **Modélisation** : comparer les anticipations adaptatives (fondées sur le passé) et rationnelles (fondées sur l'information disponible). L'écart entre anticipations et réalisations devient lui-même un signal.

### 5.2 Modèles probabilistes (approche par ensemble)
1. **VAR bayésien hiérarchique** : modélise les liens entre variables macro. Les pays partagent de l'information entre eux, ce qui est essentiel quand les données sont courtes ou de mauvaise qualité.
2. **Modèles à changement de régime (Markov-switching)** : le pays passe d'un état à l'autre (« stable », « crise », « boom des matières premières ») avec des probabilités estimées.
3. **Modèles d'événements rares** : la probabilité d'un coup d'État, d'un conflit ou d'un défaut est estimée par régression logistique ou processus de Poisson/Hawkes. Ces événements alimentent les simulations sous forme de chocs.
4. **Distributions à queues épaisses** (Student-t, distributions asymétriques) : en Afrique, les crises sont plus fréquentes que ne le prévoit une loi normale.
5. **Simulation de Monte-Carlo** : 10 000 trajectoires par pays, qui combinent les prix des matières premières, les chocs géopolitiques et climatiques et la dynamique macro. On obtient une **distribution complète** de résultats possibles, plutôt qu'un chiffre unique.
6. **Apprentissage automatique en complément** (*gradient boosting* quantile) : utilisé pour le *nowcasting* et pour détecter des relations non linéaires. Il est toujours combiné aux modèles économiques, sans les remplacer.

> **À propos du mot « quantique ».** Le projet n'a pas besoin d'informatique quantique : la simulation de Monte-Carlo classique suffit. Si le nom est conservé, il faut le présenter comme une **métaphore** : chaque économie est vue comme un ensemble d'états possibles pondérés par des probabilités, qui « se réduit » à une réalisation observée. Il ne faut pas laisser croire à l'utilisation d'un ordinateur quantique.

### 5.3 Scénarios
L'utilisateur peut tester des hypothèses du type : *« Et si le prix du cobalt baisse de 30 % et qu'une élection contestée a lieu en RDC ? »* L'outil recalcule alors les distributions.

## 6. Validation : prouver la fiabilité

- **Backtesting hors échantillon** : on entraîne le modèle sur 2000–2014, on prévoit 2015–2024, puis on compare les prévisions à la réalité.
- **Couverture** : la valeur réelle doit se trouver dans l'intervalle à 90 % environ 90 % du temps. C'est le critère principal.
- **Scores probabilistes** : CRPS (qualité d'ensemble de la distribution), score de Brier (probabilités d'événements), histogrammes PIT (calibration).
- **Comparaison** avec le modèle naïf et les prévisions FMI publiées à la même date.
- **Tests de résistance** : le modèle aurait-il signalé des risques accrus avant le COVID-19, la crise de la dette au Ghana en 2022 ou en Zambie en 2020, ou les coups d'État au Sahel ?

## 7. Architecture technique proposée

```
Simulateur-quantique-Afrique/
├── data/              # données brutes et nettoyées (Parquet)
├── ingestion/         # scripts de collecte (API Banque mondiale, FMI, ACLED…)
├── features/          # indicateurs : dépendance aux ressources, risque politique…
├── models/            # BVAR, Markov-switching, événements rares, ensemble
├── simulation/        # moteur Monte-Carlo et scénarios
├── validation/        # backtesting, calibration, scores
├── app/               # tableau de bord (Streamlit) et API
└── docs/              # méthodologie, fiches pays
```

**Outils :** Python, pandas/Polars, DuckDB, PyMC ou NumPyro (bayésien), statsmodels, scikit-learn/LightGBM, Streamlit ou Dash pour l'interface.

**Résultats affichés :** graphiques en éventail (*fan charts*), carte de l'Afrique colorée selon le risque, fiche pays, probabilités d'événements et décomposition des facteurs de risque.

### Phase 1 : collecte des données (disponible)

```bash
pip install -r requirements.txt
python -m simulateur.collecte            # Banque mondiale + FMI, 8 pays pilotes, depuis 1990
python -m pytest                         # tests (sans réseau)
```

| Élément | Contenu |
|---|---|
| `simulateur/config.py` | Pays pilotes et catalogue des indicateurs : 20 de la Banque mondiale (macro, ressources naturelles, gouvernance WGI) et 5 du FMI (WEO) |
| `simulateur/ingestion/` | Clients des API Banque mondiale (v2) et FMI (DataMapper) |
| `simulateur/qualite.py` | Rapport de couverture par pays et par indicateur |
| `data/brut/<source>/<date>/` | Réponses brutes archivées, pour la traçabilité |
| `data/propre/` | Tables Parquet au format long (`iso3, indicateur, annee, valeur`), catalogue et rapports de couverture |

Les séries du FMI contiennent ses **prévisions officielles**. Chaque collecte est enregistrée dans un fichier daté (`fmi_weo_AAAA-MM-JJ.parquet`). On constitue ainsi l'historique des prévisions du FMI, qui servira de référence à battre lors de la validation.

### Importer des fichiers téléchargés à la main

Si la collecte automatique est bloquée (pare-feu, réseau d'entreprise, quota), téléchargez les
fichiers sur les sites officiels puis importez-les ; le format est reconnu automatiquement :

```bash
python -m simulateur.importer FICHIER [FICHIER ...]
```

| Données | Où les télécharger | Fichier à importer |
|---|---|---|
| Croissance, inflation, compte courant, ressources | data.worldbank.org, page de l'indicateur, « CSV » | le ZIP tel quel, ou le CSV `API_…` |
| Plusieurs indicateurs d'un coup, gouvernance (WGI) | databank.worldbank.org, export CSV ou Excel | le fichier exporté |
| Gouvernance (WGI) ou indicateurs WDI, nouvelle plateforme | data360.worldbank.org, export CSV | par exemple `WB_WGI.csv` |
| Dette, solde budgétaire, prévisions du FMI | imf.org, base « World Economic Outlook » (téléchargement complet par pays) | `WEOApr2025all.xlsx` ou `.xls` |
| Les mêmes, plus les prix mondiaux des matières premières | data.imf.org, jeu « World Economic Outlook (WEO) », export CSV | `dataset_…_IMF.RES_WEO_….csv` |
| Prix des matières premières | Banque mondiale, « Commodity Markets » (Pink Sheet), données historiques | `CMO-Historical-Data-Annual.xlsx` |
| Coups d'État | Base de Powell et Thyne (Université du Kentucky) | `powell_thyne_coups_final.txt` |
| Autres sources (BAD, BCEAO, BEAC…) | — | CSV `iso3, indicateur, annee, valeur` |

- Seuls les 54 pays africains et les indicateurs de l'outil sont gardés ; le reste est signalé
  comme ignoré. La liste des codes est dans `data/propre/catalogue_indicateurs.csv`.
- Une valeur importée remplace la valeur déjà présente (même pays, indicateur et année).
- WEO : le millésime est lu dans le nom du fichier (`WEOApr2025all` → avril 2025) ; sinon,
  précisez `--millesime 2025-04-01`. Chaque millésime importé enrichit la comparaison avec le FMI.
- Pink Sheet : le cobalt, le lithium, le manganèse, l'uranium et les diamants n'y sont pas ; ils
  gardent des volatilités par défaut.

### Phase 2 : modèle probabiliste de base (disponible)

```bash
python -m simulateur.prevision --demo    # test sur données FICTIVES (aucun réseau nécessaire)
python -m simulateur.prevision           # sur les vraies données, après la phase 1
```

**Modèle.** VAR(1) bayésien hiérarchique sur trois variables : croissance du PIB réel, inflation (modélisée en log pour absorber les épisodes d'hyperinflation) et solde du compte courant.
- **Mise en commun entre pays.** L'a priori Normal-Inverse-Wishart est centré sur la dynamique commune aux pays du panel. Un pays aux séries courtes est ainsi ramené vers la moyenne africaine.
- **A posteriori exact.** Il est conjugué : aucune méthode MCMC n'est nécessaire.
- **Sélection des tirages.** Les dynamiques explosives sont écartées.

**Simulation.** 10 000 trajectoires par pays, qui combinent deux sources d'incertitude : celle sur les paramètres (500 tirages de l'a posteriori) et celle sur les chocs futurs. Les chocs suivent une loi de Student à 5 degrés de liberté, dont les queues épaisses rendent les crises plus probables que sous une loi normale.

**Sorties** (dans `data/resultats/`) :
| Fichier | Contenu |
|---|---|
| `previsions.csv` | Quantiles 5 / 25 / 50 / 75 / 95 % par pays, année et variable |
| `probabilites.csv` | Probabilités de récession, d'inflation > 10 % ou > 50 %, de déficit courant > 5 % du PIB, par année et sur toute la période |
| `graphiques/<ISO3>.png` | Graphiques en éventail (50 % et 90 %), avec les prévisions du FMI si elles ont été collectées |
| `backtest.csv` | Calibration hors échantillon : couverture des intervalles à 90 % et 50 %, CRPS, gain par rapport au modèle naïf |

**Backtesting.** Pour chaque année depuis 2010, le modèle est ré-estimé avec les seules données disponibles à cette date. Ses prévisions sont ensuite comparées aux valeurs réellement observées. C'est cette table qui dit si la promesse « 90 % » est tenue.

### Phase 3 : géopolitique, ressources rares et scénarios (disponible)

```bash
python -m simulateur.collecte --source coups                              # base des coups d'État
python -m simulateur.prevision --demo --scenario cobalt=-30 crise:COD=2027  # test sur données FICTIVES
python -m simulateur.prevision --scenario petrole=-25                     # sur les vraies données
```

Le modèle devient un **VARX** : deux variables exogènes s'ajoutent à la dynamique macroéconomique.

**1. Indice de prix des matières exportées** (`simulateur/modele/ressources.py`).
- **Calcul.** Pour chaque pays, l'indice vaut TE = 100 × Σ w × Δlog(prix). Le poids w est la part de chaque matière (pétrole, cobalt, cuivre, or, bauxite, cacao…) dans ses exportations de biens.
- **Simulation des prix.** Les prix futurs suivent une marche aléatoire à chocs de Student, avec des corrélations entre matières d'un même groupe : énergie, métaux, métaux précieux, agriculture.
- **Source des prix.** Les prix historiques sont lus dans `data/propre/prix_matieres.csv` ou `data/externes/prix_matieres.csv`, au format `annee,matiere,prix`. On peut les extraire du *Pink Sheet* annuel de la Banque mondiale. Le cobalt, le lithium, le manganèse et l'uranium n'y figurent pas : il faut une autre source, sinon des volatilités par défaut sont utilisées.
- ⚠️ **Parts indicatives.** Les parts d'exportation de `EXPOSITIONS` sont des **ordres de grandeur indicatifs**. Elles sont à remplacer par des parts calculées sur UN Comtrade.

**2. Risque de crise politique** (`simulateur/modele/geopolitique.py`).
- **Modèle.** Probabilité annuelle d'un coup d'État ou d'une tentative, estimée par régression logistique bayésienne. Deux facteurs : la stabilité politique (WGI, collectée en phase 1) et la survenue d'une crise dans les 5 années précédentes (le « piège des coups d'État »).
- **Données.** La base est celle de Powell & Thyne, avec les 54 pays africains.
- **Repli.** Sans historique, le modèle s'appuie sur un a priori : environ 2 % par an pour un pays stable, 11 % pour un pays très instable, 25 % après une crise récente.

**Estimation des effets.** L'effet de chaque exogène sur la croissance, l'inflation et le compte courant est estimé avec mise en commun entre pays, et ancré sur des valeurs par défaut. Sans données de prix ou de crises, le modèle reste donc utilisable.

**Backtesting honnête.** Lors de la validation, les prix et les crises futurs sont **simulés**, pas lus dans les données. Le modèle ne connaît pas à l'avance le coup d'État ou le krach de l'année suivante.

**Scénarios.** `--scenario` impose des hypothèses : `cobalt=-30` (prix en baisse de 30 % la première année) ou `crise:COD=2027` (crise forcée cette année-là). Les mêmes tirages aléatoires servent à la référence et au scénario : les écarts mesurent donc uniquement l'effet des hypothèses.

**Nouvelles sorties :**
| Fichier | Contenu |
|---|---|
| `scenario_<nom>_previsions.csv` | Médianes de référence et du scénario, et leur écart |
| `scenario_<nom>_probabilites.csv` | Probabilités d'événements, référence et scénario |
| `graphiques/<ISO3>_<nom>.png` | Graphiques en éventail du scénario |
| `effets_exogenes.csv` | Effets estimés des prix et des crises sur chaque variable |
| `modele_risque_politique.csv` | Coefficients du modèle de crise politique |
| `probabilites.csv` | Ajout de la probabilité de crise politique, par année et sur la période |

### Phase 4 : validation approfondie (disponible)

```bash
python -m simulateur.valider --demo        # test sur données FICTIVES
python -m simulateur.valider               # sur les vraies données → data/validation/rapport.md
python -m simulateur.prevision --recalibrer   # prévisions avec intervalles recalibrés
```

La commande ré-estime le modèle chaque année depuis 2005, à horizon 1 à 3 ans, puis produit un **rapport Markdown illustré** (`data/validation/rapport.md`) qui répond à six questions :

| Question | Méthode |
|---|---|
| La promesse « 90 % » est-elle tenue ? | Couverture des intervalles à tous les niveaux (10 % à 90 %) et test binomial de Kupiec. Verdict par variable et par horizon : *conforme*, *trop étroit* ou *trop large* |
| Où le modèle se trompe-t-il ? | Couverture par pays et histogrammes PIT. Un histogramme en U signale des intervalles trop étroits, une cloche des intervalles trop larges |
| Est-il plus précis que les références ? | CRPS comparé au modèle naïf, à la moyenne historique du pays et, quand des millésimes WEO ont été conservés, aux prévisions du FMI |
| Ses probabilités d'événements sont-elles fiables ? | Score de Brier et compétence par rapport à la fréquence passée de l'événement, diagramme de fiabilité, liste des épisodes rares les moins bien anticipés |
| Le contexte de la phase 3 apporte-t-il quelque chose ? | Mêmes prévisions avec et sans le contexte (matières premières et géopolitique) |
| Peut-on corriger les intervalles ? | **Recalibration conforme** : un facteur d'élargissement (ou de resserrement prudent) par variable et par horizon, estimé sur la première moitié des années et **vérifié sur la seconde** |

Le test de couverture suppose des prévisions indépendantes, ce qu'elles ne sont pas tout à fait (chocs communs comme 2020). Ses verdicts sont donc plutôt indulgents.

### Phase 5 : tableau de bord interactif (disponible)

```bash
python -m simulateur.tableau_de_bord --demo         # données FICTIVES → data/tableau_de_bord_demo.html
python -m simulateur.tableau_de_bord                # vraies données → data/tableau_de_bord.html
python -m simulateur.tableau_de_bord --recalibrer   # avec les intervalles recalibrés de la phase 4
```

Le résultat est **un seul fichier HTML autonome**. Il s'ouvre dans n'importe quel navigateur, sans serveur ni connexion Internet, et peut être envoyé par courriel. Il contient :
- **une vue d'ensemble** : carte schématique de l'Afrique (une case par pays, pour les 54 pays) colorée selon le risque choisi (récession, inflation, crise politique, déficit courant), avec un tableau de classement équivalent ;
- **des scénarios en direct** : un curseur de choc sur les prix des matières exportées par le pays (de -50 % à +50 % la première année) et une case « crise politique forcée ». Les 22 scénarios par pays sont pré-calculés, la bascule est donc instantanée ;
- **des tuiles de probabilité** pour chaque événement sur l'horizon, avec l'écart par rapport à la référence ;
- **des graphiques en éventail** (50 % et 90 %) avec la médiane de référence en pointillé quand un scénario est actif et les prévisions du FMI si elles ont été collectées. Un infobulle s'affiche au survol et au clavier (flèches), et une vue tableau est disponible sous chaque graphique ;
- **une section hypothèses et fiabilité** : exposition aux matières premières, verdicts de calibration de la phase 4, effets estimés et sources.

Le tableau de bord gère le mode sombre et n'utilise aucune ressource externe.

### Phase 6 : extension aux 54 pays africains (disponible)

L'outil couvre désormais les 54 pays de l'Union africaine, regroupés selon les
5 régions de l'ONU (Afrique du Nord, de l'Ouest, centrale, de l'Est, australe).

```bash
# Collecte complète (54 pays) ; --pilotes revient aux 8 pays pilotes
python -m simulateur.collecte
# Parts réelles des matières premières dans les exportations (UN Comtrade)
python -m simulateur.collecte --source comtrade
# Prévisions, validation et tableau de bord pour les 54 pays
python -m simulateur.prevision
python -m simulateur.valider
python -m simulateur.tableau_de_bord --recalibrer
```

- **Expositions aux matières premières** : calculées à partir des exportations
  déclarées à UN Comtrade (dernière année disponible, 2020–2024), par codes du
  Système harmonisé (ex. cobalt : 2605, 2822, 8105). L'API publique limite le
  nombre de requêtes : en cas de quota atteint, la collecte s'arrête proprement,
  garde les pays déjà obtenus et il suffit de la relancer plus tard. Les pays sans
  données Comtrade gardent une table indicative (approximative, signalée comme
  telle dans le tableau de bord).
- **Estimation robuste** : les observations extrêmes (guerres, hyperinflations)
  sont écartées de la dynamique commune africaine pour qu'un seul pays ne
  déforme pas les prévisions des 53 autres ; elles restent utilisées pour le pays
  concerné.
- **Tableau de bord** : filtre par région, liste des pays groupée par région,
  source des expositions affichée pour chaque pays.
- **Limite constatée** : sur la démo, les intervalles de croissance sont trop
  étroits uniquement à cause de 2020 (choc commun à tous les pays : couverture
  30 % cette année-là, 89 % sur les autres années). Les chocs communs à tout le
  continent ne sont pas encore modélisés.

### Phase 7 : chocs communs au continent (disponible)

Certaines années frappent tous les pays à la fois (2009, 2020, l'inflation mondiale de 2022).
Jusqu'à la phase 6, les chocs de chaque pays étaient tirés indépendamment : ces années-là, la
plupart des pays sortaient ensemble de leur intervalle à 90 %.

- **Facteur commun** : le modèle est estimé une première fois ; la moyenne annuelle des surprises
  de tous les autres pays donne le choc commun de l'année. Le modèle est ré-estimé avec ce facteur,
  et chaque pays y a sa propre sensibilité (a priori 1).
- **Crises continentales** : le facteur futur est simulé selon deux régimes, normal et « crise
  continentale » (années où le facteur dépasse 3,5 écarts-types ; probabilité annuelle estimée avec
  un a priori d'une crise tous les 20 ans).
- **Même monde pour tous les pays** : dans une simulation donnée, tous les pays voient les mêmes
  prix mondiaux des matières premières et le même choc commun. D'où de nouvelles probabilités
  jointes : nombre de pays en récession, probabilité d'une « crise généralisée » (au moins un tiers
  des pays en récession la même année) → `data/resultats/continent.csv`.
- **Scénario** : `--scenario crise_continentale=2027` ; case à cocher dans le tableau de bord.
- **Validation** : le test de couverture traite désormais les prévisions d'une même année comme un
  bloc ; le rapport compare le modèle avec et sans chocs communs, année par année.

Sur la démo (données fictives), la couverture à 90 % passe de 87,4 % à 89,5 % pour la croissance,
de 87,6 % à 88,4 % pour l'inflation et de 88,0 % à 89,0 % pour le compte courant. Une année comme
2020 reste mal couverte (57 %) : elle n'était pas prévisible un an plus tôt, et c'est le rôle des
autres années (plus de 90 %) de compenser en moyenne.

### Phase 8 : forme des chocs et probabilités plus fiables (disponible)

- **Forme réelle des chocs** : au lieu d'une loi symétrique imposée (Student), le simulateur tire
  ses chocs parmi les surprises passées de tous les pays, ramenées à l'échelle de chaque pays.
  Il garde ainsi l'asymétrie observée : l'inflation surprend plus souvent à la hausse qu'à la
  baisse. Repli automatique sur la loi de Student quand l'historique est trop court
  (`forme_chocs="student"` pour forcer l'ancienne méthode).
- **Chocs communs** : les années ordinaires passées sont rééchantillonnées, et le catalogue des
  crises continentales comprend désormais une flambée des prix alimentaires et énergétiques
  (type 2008 ou 2022), en plus d'une récession mondiale.
- **Resserrer avec prudence** : sur la démo, un resserrement estimé sur une période calme
  faisait tomber la couverture à 84 % sur la période suivante. La recalibration ne resserre donc
  un intervalle que s'il contient encore 93 % des réalisations passées (voir « Données réelles »).
- **Probabilités d'événements** : le rapport mesure l'« écart de fiabilité » (quand le simulateur
  annonce p %, l'événement survient-il p % du temps ?) et teste une correction de Platt hors
  échantillon. Elle n'est appliquée (`--recalibrer`) que là où elle améliore le score de Brier sur
  des années non vues.

Sur la démo (données fictives), l'inflation à 1 an passe de 87,1 % à 88,1 % de couverture (verdict
« conforme ») ; avec la recalibration, les 9 combinaisons variable × horizon sont entre 89 % et 92 %
sur les années non vues. Les probabilités de récession sont fiables en moyenne (15,7 % annoncés,
14,9 % observés). Limite : la correction de Platt ne se généralise pas sur la démo (meilleure sur
3 cas sur 9 seulement) ; les probabilités d'inflation > 10 % restent un peu trop tranchées
(écart de fiabilité d'environ 6 points).

### Phase 9 : dette publique et solde budgétaire (disponible)

La dette n'est pas une variable de plus du modèle : elle suit une identité comptable, appliquée à
chacune des 10 000 trajectoires de croissance et d'inflation déjà simulées :

    dette_t = dette_{t-1} / ((1 + croissance)(1 + inflation)) − solde budgétaire_t + ajustement_t

- **Données** : dette brute et solde budgétaire des administrations publiques du FMI (WEO),
  déjà collectés par la phase 1. Pas de prévision de dette pour un pays sans ces données.
- **Solde budgétaire** : équation estimée sur tous les pays (inertie, réaction à la croissance,
  à la dette passée et aux crises politiques), avec un niveau propre à chaque pays.
- **Ajustements** (dépréciation sur la dette en devises, arriérés, annulations…) : tirés parmi
  ceux du passé ; les annulations massives des initiatives PPTE et IADM sont bornées.
- **Événements** : dette > 70 % du PIB (seuil d'alerte du FMI pour les pays émergents ; les
  seuils pour les pays à faible revenu sont plus bas) et déficit public > 5 % du PIB.
- **Partout** : graphiques, scénarios (une crise politique ou continentale creuse le déficit),
  backtest et recalibration, tableau de bord (deux graphiques et deux indicateurs de plus), et
  comparaison avec les prévisions de dette du FMI.

Sur la démo (données fictives), l'équation budgétaire retrouve les comportements plantés ;
la dette est couverte à 88–89 % et sa prévision est 33 % plus précise que « dette inchangée » ;
la probabilité de dette > 70 % est fiable (13 % annoncés, 13 % observés à 1 an). Le solde
budgétaire est un peu trop étroit (87–88 %) ; la recalibration le corrige mais dépasse
légèrement (93–94 % à 2–3 ans). Limites : l'inflation des prix à la consommation remplace le
déflateur du PIB ; la part de dette en devises n'est pas modélisée (elle passe par les
ajustements) ; pas de probabilité de défaut de paiement, faute de base d'événements de défaut.

### Premiers résultats sur données réelles (FMI, WEO d'octobre 2026)

Premier passage de toute la chaîne sur des données réelles : l'export CSV du portail data.imf.org
(54 pays, 5 indicateurs depuis 1980, prix mondiaux de 10 matières). Il manque encore la Banque
mondiale (le FMI la remplace), la base des coups d'État (le risque politique reste à sa valeur a
priori, la même pour tous les pays) et les prix de l'or, du cobalt, du lithium et du manganèse.

Ce que les données réelles ont imposé :
- **Inflation bornée entre −50 % et 1 000 % par an.** L'hyperinflation du Zimbabwe (231 millions
  de % en 2008) faisait diverger les simulations et les scores. Au-delà de 1 000 %, la valeur se
  lit « 1 000 % ou plus », dans les données comme dans les prévisions et la validation.
- **Estimation sur les 15 dernières années de chaque pays.** Avec toute l'histoire depuis 1980,
  le modèle ramenait la RD Congo vers ses hyperinflations des années 1990 (médiane 2027 : 55 %,
  pour 7 % observés en 2025). Sur le backtest réel, 15 ans donnent la meilleure inflation (CRPS
  7,1 contre 7,8) sans dégrader le reste. Réglage : `FENETRE_ANNEES` dans
  `simulateur/modele/preparation.py`.
- **Resserrer les intervalles trop larges, avec prudence.** Dette et solde budgétaire couvraient
  96 à 100 % au lieu de 90 %. La recalibration peut maintenant les resserrer, si l'excès de
  largeur est statistiquement net et en visant 93 %. Hors échantillon : dette 91 %, solde 92–95 %.

- **Échelles robustes dans le modèle budgétaire.** Quelques séries aberrantes (Guinée
  équatoriale : écart-type de 90 points de PIB, São Tomé, Libye) portaient l'incertitude
  budgétaire « commune » à 17 points de PIB, et tous les pays en héritaient. Avec des médianes
  d'écarts absolus, elle tombe à 1,8 point : la dette et le solde budgétaire couvrent 88 à 93 %
  (au lieu de 96 à 100 %), et la probabilité d'un déficit > 5 % du PIB est juste (27 % annoncés,
  26 % observés, contre 40 % avant).

Couverture des intervalles à 90 % (backtest 2005-2025, avant recalibration) : croissance 88–90 %,
inflation 90–92 %, compte courant 87–89 %, dette 91–93 %, solde budgétaire 88–91 %. Le modèle
bat la prévision naïve de 17 à 39 % selon la variable (CRPS). Points faibles : en valeur médiane,
la dette est un peu moins bien prévue que par « dette inchangée » (biais de −1 point par an,
concentré sur 2013-2016 et 2020, chocs continentaux qu'aucun modèle ne voyait venir ; proche de
zéro sur 2021-2025) ; pour le Zimbabwe, le modèle prévoit encore une inflation très élevée
(médiane 2027 : 174 %) quand le FMI prévoit 5 % ; pour la Zambie, il ignore la restructuration de
la dette (médiane 2027 : 100 % du PIB, contre 77 % pour le FMI).

**Stabilité politique (WGI, export Data360 de la Banque mondiale).** Avec les scores de
stabilité politique 1996-2025, le risque de coup d'État n'est plus le même pour tous les pays :
sur 2026-2030, il va de 3 % (Seychelles, Botswana) à 57 % (Mali), 20 % en moyenne. Faute de base
des coups d'État, ces chiffres viennent de l'a priori du modèle (constante −3,9, pente −0,9 par
point de stabilité) et ne sont **pas encore validés** sur l'histoire. Sans cette base, le modèle
ne cherche plus à estimer sa pente : sinon, 1 605 années-pays « sans coup recensé » lui faisaient
conclure que les coups n'arrivent jamais (risque ramené à moins de 2 %).

## 8. Feuille de route

| Phase | Durée indicative | Livrable |
|---|---|---|
| 0. Cadrage | 2 semaines | Ce document, liste des variables, choix des pays pilotes |
| 1. Données | 1–2 mois | Pipeline automatique pour les 5–8 pays pilotes |
| 2. Modèle de base | 1–2 mois | BVAR + Monte-Carlo, premières distributions |
| 3. Géopolitique et ressources | 2 mois | Modules de chocs, scénarios matières premières |
| 4. Validation | 1 mois | Rapport de backtesting, calibration à 90 % vérifiée |
| 5. Interface | 1 mois | Tableau de bord interactif |
| 6. Extension | continue | 54 pays (fait), mise à jour mensuelle |
| 7. Chocs communs | fait | Facteur continental, crises généralisées, test par grappes |
| 8. Fiabilité des risques | fait | Chocs empiriques, recalibration prudente des intervalles et des probabilités |
| 9. Dette publique | fait | Identité de la dette, solde budgétaire, seuils d'alerte |

## 9. Limites et éthique

- **Qualité des données** : séries manquantes, révisions importantes du PIB (le Nigeria et le Ghana ont rebasé leur PIB) et secteur informel mal mesuré. L'outil doit afficher l'incertitude des données elles-mêmes.
- **Imprévisibilité réelle** : certains chocs (pandémie, coup d'État soudain) ne sont pas prévisibles avec précision. L'outil donne des **probabilités**, pas des certitudes.
- **Usage responsable** : des probabilités de coup d'État ou de défaut de paiement publiées pour un pays sont des informations sensibles. Il faut documenter la méthode, éviter tout effet autoréalisateur et préciser que l'outil est une **aide à la décision**.
- **Transparence** : code et méthodologie ouverts, pour que chaque prévision soit traçable.

## 10. Publics cibles

Ministères des finances, banques centrales, investisseurs et fonds, organisations internationales et ONG, chercheurs et étudiants en économie du développement, journalistes économiques.

---

*Pitch en une phrase :* **Un simulateur ouvert qui transforme les données macroéconomiques, géopolitiques et minières de l'Afrique en probabilités calibrées sur l'avenir économique de chaque pays.**
