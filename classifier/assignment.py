"""
=====================================================================
 assignment.py
 Affectation optimale multi-candidats / multi-postes (algorithme hongrois).

 Différence avec la classification individuelle : au lieu que chaque CV
 prenne son meilleur score sans se soucier des autres candidats, on
 cherche la répartition qui maximise le score global, sous contrainte
 de capacité (nombre de places) par poste.
=====================================================================
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def optimal_assignment(candidates, posts_capacity: dict, score_matrix: np.ndarray):
    """
    candidates      : liste des noms/identifiants des candidats (longueur N)
    posts_capacity  : dict {nom_du_poste: nombre_de_places}
    score_matrix    : matrice (N candidats x M postes) de scores de
                       compatibilité. L'ordre des colonnes doit correspondre
                       à list(posts_capacity.keys()).

    Retourne une liste de tuples (candidat, poste_affecté, score),
    triée par score décroissant.
    """
    posts = list(posts_capacity.keys())

    expanded_posts = []
    expanded_post_index = []
    for j, p in enumerate(posts):
        n_places = posts_capacity[p]
        expanded_posts.extend([p] * n_places)
        expanded_post_index.extend([j] * n_places)

    n_candidates = len(candidates)
    n_slots = len(expanded_posts)

    cost_matrix = np.zeros((n_candidates, n_slots))
    for i in range(n_candidates):
        for k in range(n_slots):
            j = expanded_post_index[k]
            cost_matrix[i, k] = -score_matrix[i, j]

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    results = []
    for i, k in zip(row_ind, col_ind):
        results.append((candidates[i], expanded_posts[k], float(-cost_matrix[i, k])))

    results.sort(key=lambda r: r[2], reverse=True)
    return results
