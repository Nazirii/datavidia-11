"""Group pairs that most likely come from the same site/event (consensus clustering on DINOv3 content).

Images of one disaster come from one area, so grouping lets damage evidence be aggregated over
many tiles instead of trusting a single noisy pair.
"""
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import normalized_mutual_info_score, silhouette_score


def l2(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def representation(spaces, keys, dim=64, seed=42):
    x = np.concatenate([l2(spaces[k]) for k in keys], axis=1)
    return l2(PCA(dim, random_state=seed, whiten=False).fit_transform(x))


def coassociation(x, ks=(24, 32, 40, 48), seeds=range(5)):
    n = len(x)
    co = np.zeros((n, n), np.float32)
    runs = []
    for k in ks:
        for s in seeds:
            lab = KMeans(k, n_init=4, random_state=s).fit_predict(x)
            co += (lab[:, None] == lab[None, :])
            runs.append(lab)
    return co / len(runs), runs


def consensus(co, n_clusters):
    model = AgglomerativeClustering(n_clusters=n_clusters, metric="precomputed", linkage="average")
    return model.fit_predict(1.0 - co)


def group(spaces, n_clusters=32, keys=("sat_content", "lvd_content"), seed=42, verbose=True, cache=None):
    if cache is not None and "co" in cache:
        x, co, runs = cache["x"], cache["co"], cache["runs"]
    else:
        x = representation(spaces, keys, seed=seed)
        co, runs = coassociation(x)
        if cache is not None:
            cache.update(x=x, co=co, runs=runs)
    lab = consensus(co, n_clusters)
    if verbose:
        sizes = np.bincount(lab)
        # agreement of independent clusterings built only on pre images vs only on post images
        pre = representation(spaces, [k.replace("content", "pre") for k in keys], seed=seed)
        post = representation(spaces, [k.replace("content", "post") for k in keys], seed=seed)
        a = KMeans(n_clusters, n_init=4, random_state=0).fit_predict(pre)
        b = KMeans(n_clusters, n_init=4, random_state=0).fit_predict(post)
        stab = np.mean([normalized_mutual_info_score(runs[i], runs[i + 1]) for i in range(0, len(runs) - 1)])
        print(f"clusters={n_clusters} sizes min/median/max={sizes.min()}/{int(np.median(sizes))}/{sizes.max()} "
              f"silhouette={silhouette_score(x, lab, metric='cosine'):.3f} "
              f"pre-vs-post NMI={normalized_mutual_info_score(a, b):.3f} run-to-run NMI={stab:.3f}")
    return lab, x
