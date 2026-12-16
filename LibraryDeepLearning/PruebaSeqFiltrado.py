from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mutual_info_score
from scipy.spatial.distance import pdist
import numpy as np
import pandas as pd

def TestFiltradoSeq1Seq2(Training_Library: np.ndarray, N: int) -> np.ndarray:

    df = pd.DataFrame(Training_Library[:, [0, 1, 6]],
                      columns=["seq1", "seq2", "score"])
    df_mean = df.groupby(["seq1", "seq2"])["score"].mean().reset_index()
    mean_df_sorted = df_mean.sort_values(by="score", ascending=False)
    df_stats = df.groupby(["seq1", "seq2"]).agg(
        mean_score=("score", "mean"),
        count=("score", "size")
    ).reset_index()
    pivot = df_mean.pivot(index="seq1", columns="seq2", values="score")
    pivot2 = df_mean.pivot(index="seq2", columns="seq1", values="score")

    from sklearn.metrics import mutual_info_score
    from scipy.spatial.distance import pdist

    # Medir “interrelación” entre x1 y x2 (clave)
    topN = mean_df_sorted.head(N)
    topN["seq1"].value_counts()
    topN["seq2"].value_counts()
    # Mutual Information (recomendado)
    mi = mutual_info_score(topN["seq1"], topN["seq2"])
    print(mi)
    # Cobertura del espacio de combinaciones
    all_pairs = mean_df_sorted[["seq1", "seq2"]].drop_duplicates()
    top_pairs = topN[["seq1", "seq2"]].drop_duplicates()
    coverage = len(top_pairs) / len(all_pairs)
    print(coverage)

    # Distancia entre combinaciones top
    X = topN[["seq1", "seq2"]].values
    distances = pdist(X, metric="euclidean")
    print("media distancia:", distances.mean())
    print("min distancia:", distances.min())

    # Frontera entre regiones buenas (MUY importante)
    from scipy.spatial import ConvexHull
    X = topN[["seq1", "seq2"]].values
    hull = ConvexHull(X)
    hull_points = X[hull.vertices]

    def interpolate(p1, p2, n=10):
        alphas = np.random.rand(n, 1)
        return (1 - alphas) * p1 + alphas * p2

    new_points = []
    for _ in range(100):
        i, j = np.random.choice(len(hull_points), 2, replace=False)

        p_new = interpolate(hull_points[i], hull_points[j], n=1)[0]
        new_points.append(p_new)
    new_points = np.array(new_points)

    from sklearn.neighbors import NearestNeighbors
    X = topN[["seq1", "seq2"]].values
    nn = NearestNeighbors(n_neighbors=5).fit(X)
    _, idx = nn.kneighbors(X)
    i = np.random.randint(len(X))
    j = np.random.choice(idx[i][1:])  # vecino cercano
    p_new = (X[i] + X[j]) / 2

    # Selecciona zonas malas para el modelo
    stats = df.groupby(["seq1", "seq2"]).agg(
        mean=("score", "mean"),
        std=("score", "std"),
        count=("score", "size")
    ).reset_index()

    uncertain = stats[
        (stats["count"] < 20) |
        (stats["std"] > stats["std"].mean())
        ]
    uncertain2 = stats[
        (stats["std"] > stats["std"].mean())
    ]

    topN_expanded = ExpansiónTopN(df_mean, topN)
    topN_expanded_sorted = df_mean.sort_values(by="score", ascending=False)
    # Cobertura del espacio de combinaciones
    all_pairs = topN_expanded_sorted[["seq1", "seq2"]].drop_duplicates()
    top_pairs = topN_expanded[["seq1", "seq2"]].drop_duplicates()
    coverage = len(top_pairs) / len(all_pairs)
    print("Coverage 2: "+coverage)

def ExpansiónTopN(mean_df, topN):

    X_all = mean_df[["seq1","seq2"]].values
    X_top = topN[["seq1","seq2"]].values

    # Entrenar kNN sobre el espacio completo
    nn = NearestNeighbors(n_neighbors=10, metric="euclidean")
    nn.fit(X_all)

    # Buscar vecinos de los puntos del topN
    distances, indices = nn.kneighbors(X_top)

    # Extraer candidatos vecinos
    candidate_idx = np.unique(indices.flatten())
    X_candidates = X_all[candidate_idx]

    # Eliminar los que ya están en topN
    top_set = set(map(tuple, X_top))
    mask = np.array([
        tuple(x) not in top_set
        for x in X_candidates
    ])

    X_new = X_candidates[mask]

    # Añadir score y re-ranking
    df_new = pd.DataFrame(X_new, columns=["seq1","seq2"])
    df_new = df_new.merge(
        mean_df,
        on=["seq1","seq2"],
        how="left"
    )

    #Expandir topN
    topN_expanded = pd.concat([topN, df_new])
    topN_expanded = topN_expanded.sort_values(
        "score", ascending=False
    )

    return topN_expanded


def FilterLibrarybyLowSequences(self, library, N) -> np.array:

    topN = CalculateTopNSequencesAlignments(library, N)

    # Crear conjunto de pares válidos
    top_pairs = set(zip(topN["seq1"], topN["seq2"]))

    # Máscara de filas a conservar
    mask = np.array([
        (x1, x2) in top_pairs
        for x1, x2 in library[:, :2]
    ])

    # Dataset filtrado
    train_lib_filtered = library[mask]

    if False: print("Original:", len(library))
    if False: print("Filtrado:", len(train_lib_filtered))

    return train_lib_filtered


def CalculateTopNSequencesAlignments(lib, N):

    print ("Calculate top-"+str(N)+" sequences alignments:")
    df = pd.DataFrame(lib[:, [0, 1, 6]], columns=["seq1", "seq2", "score"])
    df_mean = df.groupby(["seq1", "seq2"])["score"].mean().reset_index()
    mean_df_sorted = df_mean.sort_values(by="score", ascending=False)
    df_stats = df.groupby(["seq1", "seq2"]).agg(
        mean_score=("score", "mean"),
        count=("score", "size")
    ).reset_index()
    pivot = df_mean.pivot(index="seq1", columns="seq2", values="score")
    pivot2 = df_mean.pivot(index="seq2", columns="seq1", values="score")

    # Medir “interrelación” entre x1 y x2 (clave)
    topN = mean_df_sorted.head(N)
    topN["seq1"].value_counts()
    topN["seq2"].value_counts()

    # Mutual Information
    mi = mutual_info_score(topN["seq1"], topN["seq2"])
    if False: print("\tMutual Information: "+str(mi))

    # Cobertura del espacio de combinaciones
    all_pairs = mean_df_sorted[["seq1", "seq2"]].drop_duplicates()
    top_pairs = topN[["seq1", "seq2"]].drop_duplicates()
    coverage = len(top_pairs) / len(all_pairs)
    if False: print("\tCoverage: "+str(coverage))

    # Distancia entre combinaciones top
    X = topN[["seq1", "seq2"]].values
    distances = pdist(X, metric="euclidean")
    if False: print("\tDistancia media:", distances.mean())
    if False: print("\tDistancia mínima:", distances.min())
    
    return topN
