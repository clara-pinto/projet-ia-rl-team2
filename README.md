# Projet IA — Optimisation d'allure de course par apprentissage par renforcement (RL)

Projet réalisé dans le cadre du module IA / Apprentissage par renforcement (**Team 2**). Il combine une analyse de données de course, un clustering de profils de coureurs (`cluster_id`), une simulation d'allure par apprentissage par renforcement sur 10 km (vitesse, coût cardiaque / FC et seuils énergétiques) ainsi qu'une interface web interactive avec **Streamlit**.

## Contenu du dépôt

* `Projet_Appr_Renfo.ipynb` : notebook principal contenant la préparation des données, le clustering des profils (`cluster_id`), la modélisation et la simulation de course par apprentissage par renforcement.
* `app.py` : application web Streamlit permettant de renseigner le profil d'un coureur, d'afficher un tableau d'optimisation de course et de lancer une simulation interactive via le bouton **Start**.
* `.gitignore` : fichiers et dossiers exclus du suivi Git.

## Prérequis et installation

* **Python** : 3.13.7 recommandé.
* **Environnement virtuel** : `.venv` à la racine du dossier projet.

### 1. Activer l'environnement virtuel (PowerShell sous Windows)

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& ".\.venv\Scripts\Activate.ps1"
