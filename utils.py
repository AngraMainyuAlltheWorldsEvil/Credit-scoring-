import numpy as np
import pickle

import matplotlib.pyplot as plt


from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    roc_curve,
    auc,
    make_scorer
)

from sklearn.model_selection import GridSearchCV


from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
import shap


# Fonction qui évalue un modèle : matrice de confusion, accuracy, précision, rappel et courbe ROC

def evaluate_model(model, X_test, y_test, model_name=""):
    """
    Évalue un modèle de classification à l'aide de plusieurs métriques.

    Cette fonction calcule et affiche :
    - la matrice de confusion (bonnes prédictions et erreurs),
    - l'accuracy (taux de réussite global),
    - la précision (qualité des prédictions positives),
    - le rappel (capacité à retrouver les vrais positifs),
    - un score final qui combine accuracy et meilleure métrique.

    Elle trace également la courbe ROC et affiche l'AUC,
    ce qui permet d'évaluer la capacité du modèle à séparer les classes.

    La fonction renvoie le score final pour faciliter la comparaison entre modèles.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    print(f" {model_name} ")
    print("Matrice de confusion :", cm)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)

    print(f"Accuracy  : {acc:.4f}")
    print(f"Précision : {prec:.4f}")
    print(f"Rappel    : {rec:.4f}")

    best_metric = max(prec, rec)

    score_final = (acc + best_metric) / 2
    print(f"Score final : {score_final:.4f}")

    # ROC + AUC
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_value = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc_value:.3f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC - " + model_name)
    plt.legend()
    plt.show()

    return score_final





def run_classifieurs(classifieurs, X_train, y_train, X_test, y_test):
    """
    Entraîne chaque modèle, affiche ses résultats et sélectionne le meilleur.

    La fonction :
    - entraîne chaque classifieur fourni,
    - évalue ses performances avec evaluate_model(),
    - enregistre le score final de chaque modèle,
    - identifie le modèle ayant obtenu le meilleur score.

    Elle affiche ensuite le meilleur modèle et son score,
    puis renvoie ce modèle ainsi que tous les résultats obtenus.
    """
    results = {}

    for name, clf in classifieurs.items():
        clf.fit(X_train, y_train)
        score = evaluate_model(clf, X_test, y_test, model_name=name)
        results[name] = score

    best_model_name = max(results, key=results.get)
    best_model = classifieurs[best_model_name]

    print("\nMEILLEUR MODELE :")
    print(f"{best_model_name} avec score {results[best_model_name]:.4f}")

    return best_model, results

def plot_variable_importance(Xtrain, Ytrain, nom_cols):
    """
    Calcule et affiche l'importance des variables à l'aide d'une Random Forest.

    La fonction :
    - entraîne une RandomForestClassifier sur les données d'entraînement,
    - calcule l'importance de chaque variable,
    - trie les variables selon leur importance,
    - affiche les valeurs d'importance,
    - génère un graphique en barres montrant l'importance relative des features.

    Elle renvoie l'ordre des variables triées par importance.
    """
    clf = RandomForestClassifier(n_estimators=1000, random_state=1)
    clf.fit(Xtrain, Ytrain)

    importances = clf.feature_importances_

    std = np.std([tree.feature_importances_ for tree in clf.estimators_], axis=0)

    sorted_idx = np.argsort(importances)[::-1]

    print("Variables triées par importance :")
    for i in sorted_idx:
        print(f"{nom_cols[i]} : {importances[i]:.4f}")

    padding = np.arange(len(importances)) + 0.5
    plt.figure(figsize=(10, 6))
    plt.barh(padding, importances[sorted_idx], xerr=std[sorted_idx], align='center')
    plt.yticks(padding, np.array(nom_cols)[sorted_idx])
    plt.xlabel("Importance relative")
    plt.title("Importance des variables ")
    plt.gca().invert_yaxis()
    plt.show()

    return sorted_idx
def select_optimal_variables(Xtrain, Xtest, Ytrain, Ytest, sorted_idx, best_model):
    """
    Teste différents nombres de variables et identifie celles qui donnent la meilleure accuracy.

    La fonction :
    - ajoute progressivement les variables selon l'ordre d'importance donné,
    - entraîne le meilleur modèle avec 1, puis 2, puis 3 variables, etc.,
    - calcule l'accuracy obtenue pour chaque nombre de variables,
    - affiche un graphique montrant l'évolution de l'accuracy,
    - indique le nombre optimal de variables donnant la meilleure performance.

    Elle renvoie le tableau des scores pour tous les nombres de variables testés.
    """
    n_features = Xtrain.shape[1]
    scores = np.zeros(n_features)

    for f in range(n_features):
        Xtrain_f = Xtrain[:, sorted_idx[:f+1]]
        Xtest_f  = Xtest[:, sorted_idx[:f+1]]

        best_model.fit(Xtrain_f, Ytrain)
        y_pred = best_model.predict(Xtest_f)

        scores[f] = accuracy_score(Ytest, y_pred)

    # Graphique
    plt.figure(figsize=(8, 5))
    plt.plot(scores, marker="o")
    plt.xlabel("Nombre de variables utilisées")
    plt.ylabel("Accuracy")
    plt.title("Évolution de l'accuracy en fonction des variables")
    plt.grid(True)
    plt.show()

    best_f = np.argmax(scores)
    print(f"Meilleure accuracy : {scores[best_f]:.4f} avec {best_f + 1} variables")

    return scores
def explain_with_shap(best_model, Xtrain, Xtest, nom_cols):
    """
    Explique le modèle à l’aide de SHAP en montrant l'importance globale et locale des variables.

    La fonction :
    - crée un explainer SHAP basé sur les prédictions du modèle,
    - calcule les valeurs SHAP sur un échantillon du jeu de test,
    - affiche un summary plot (vue globale) pour visualiser l’impact des variables,
    - affiche aussi un graphique en barres pour voir l’importance moyenne des features.

    Elle renvoie les valeurs SHAP calculées.
    """
    explainer = shap.KernelExplainer(best_model.predict_proba, Xtrain[:100])

    shap_values = explainer.shap_values(Xtest[:100])

    print("Importance globale des variables (classe 1)")
    shap.summary_plot(shap_values[1], Xtest[:100], feature_names=nom_cols)

    print("Importance moyenne des variables (classe 1)")
    shap.summary_plot(shap_values[1], Xtest[:100], feature_names=nom_cols, plot_type="bar")

    return shap_values

# On crée notre propre métrique : (accuracy + précision) /2
def custom_metric(y_test, y_pred):
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    return (acc + prec) / 2

custom_scorer = make_scorer(custom_metric)

def tune_best_model(Xtrain, Ytrain, param_grid, scorer):
    """
    Recherche les meilleurs hyperparamètres pour un KNN à l’aide d’une GridSearchCV.

    La fonction :
    - crée un classifieur KNN,
    - teste toutes les combinaisons d’hyperparamètres fournies dans param_grid,
    - utilise une validation croisée (cv=5) pour évaluer chaque configuration,
    - sélectionne celle qui obtient le meilleur score selon la métrique choisie.

    Elle affiche les meilleurs paramètres et leur score,
    puis renvoie le meilleur modèle entraîné, les paramètres trouvés et le score associé.
    """
    knn = KNeighborsClassifier()

    grid = GridSearchCV(
        estimator=knn,
        param_grid=param_grid,
        scoring=scorer,
        cv=5,
        n_jobs=-1,
        verbose=1
    )

    grid.fit(Xtrain, Ytrain)

    print("Meilleurs paramètres trouvés :")
    print(grid.best_params_)

    print("Meilleur score :")
    print(grid.best_score_)

    return grid.best_estimator_, grid.best_params_, grid.best_score_
def create_pipeline(X_train, y_train, sorted_idx, nb_variables, best_params, filename="pipeline_credit.pkl"):
    """
    Crée et entraîne un pipeline complet pour le modèle final.

    La fonction :
    - sélectionne les nb_variables les plus importantes selon sorted_idx,
    - construit un KNN paramétré avec les meilleurs hyperparamètres trouvés,
    - ajoute un StandardScaler au pipeline (et une PCA si au moins 3 variables),
    - entraîne le pipeline sur les données sélectionnées,
    - sauvegarde le pipeline et la liste des variables retenues dans un fichier pickle.

    Elle renvoie le pipeline entraîné ainsi que les indices des variables sélectionnées.
    """

    selected_features = sorted_idx[:nb_variables]
    X_train_sel = X_train[:, selected_features]

    knn = KNeighborsClassifier(
        n_neighbors = best_params["n_neighbors"],
        metric      = best_params["metric"],
        weights     = best_params["weights"]
    )

    steps = [("scaler", StandardScaler())]

    if nb_variables >= 3:
        steps.append(("pca", PCA(n_components=3)))
    else:
        print(f" PCA ignorée car seulement {nb_variables} variables sélectionnées.")

    steps.append(("model", knn))

    pipeline = Pipeline(steps)

    pipeline.fit(X_train_sel, y_train)

    with open(filename, "wb") as f:
        pickle.dump({
            "pipeline": pipeline,
            "selected_features": selected_features
        }, f)

    print("Pipeline sauvegardé dans :", filename)

    return pipeline, selected_features
