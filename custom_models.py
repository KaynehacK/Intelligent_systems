import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

def convert_to_array(X):
    if hasattr(X, "toarray"):  # Если это разреженная матрица Scipy
        return X.toarray()
    return np.asarray(X)

# --- 1. ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ ---
class LogisticRegression(BaseEstimator, ClassifierMixin):
    def __init__(self, learning_rate=0.01, n_iters=1000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights_ = None
        self.bias_ = None

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def fit(self, X, y):
        X = convert_to_array(X)
        y = np.asarray(y)

        n_samples, n_features = X.shape
        self.weights_ = np.zeros(n_features)
        self.bias_ = 0

        # Градиентный спуск
        for _ in range(self.n_iters):
            linear_model = np.dot(X, self.weights_) + self.bias_
            y_predicted = self._sigmoid(linear_model)

            # Вычисляем градиенты
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            # Обновляем веса
            self.weights_ -= self.lr * dw
            self.bias_ -= self.lr * db
        return self

    def predict(self, X):
        X = convert_to_array(X)
        linear_model = np.dot(X, self.weights_) + self.bias_
        y_predicted = self._sigmoid(linear_model)
        return [1 if i > 0.5 else 0 for i in y_predicted]


# --- 2. МЕТОД K-БЛИЖАЙШИХ СОСЕДЕЙ ---
class KNN(BaseEstimator, ClassifierMixin):
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train_ = convert_to_array(X)
        self.y_train_ = np.asarray(y)
        return self

    def predict(self, X):
        X = convert_to_array(X)
        predictions = [self._predict(x) for x in X]
        return np.array(predictions)

    def _predict(self, x):
        distances = [np.sqrt(np.sum((x - x_train) ** 2)) for x_train in self.X_train_]
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = [self.y_train_[i] for i in k_indices]
        most_common = max(set(k_nearest_labels), key=k_nearest_labels.count)
        return most_common


# --- 3. ДЕРЕВО РЕШЕНИЙ (Упрощенное) ---

class DecisionTree(BaseEstimator, ClassifierMixin):
    def __init__(self, max_depth=10, min_samples_split=2, class_weight=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.class_weight = class_weight
        self.tree_ = None
        self.feature_importances_ = None

    def fit(self, X, y):
        X = convert_to_array(X)
        y = np.asarray(y)
        self.n_features_ = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_)

        # Расчет весов классов
        if self.class_weight == 'balanced':
            unique, counts = np.unique(y, return_counts=True)
            n_samples = len(y)
            self.weights_dict = {c: n_samples / (len(unique) * count) for c, count in zip(unique, counts)}
        else:
            self.weights_dict = {c: 1.0 for c in np.unique(y)}

        self.tree_ = self._build_tree(X, y)
        # Нормализация важности признаков
        if np.sum(self.feature_importances_) > 0:
            self.feature_importances_ /= np.sum(self.feature_importances_)
        return self

    def _gini(self, y):
        m = len(y)
        if m == 0: return 0
        # Взвешенный Джини
        counts = {}
        total_w = 0
        for val in y:
            w = self.weights_dict.get(val, 1.0)
            counts[val] = counts.get(val, 0) + w
            total_w += w

        score = 1.0 - sum((counts[c] / total_w) ** 2 for c in counts)
        return score

    def _best_split(self, X, y):
        best_gini = 999
        best_idx, best_thr = None, None

        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split:
            return None, None

        for idx in range(n_features):
            thresholds = np.unique(X[:, idx])
            for thr in thresholds:
                left_mask = X[:, idx] <= thr
                if np.sum(left_mask) == 0 or np.sum(left_mask) == len(y):
                    continue

                g = (np.sum(left_mask) * self._gini(y[left_mask]) +
                     np.sum(~left_mask) * self._gini(y[~left_mask])) / len(y)

                if g < best_gini:
                    best_gini, best_idx, best_thr = g, idx, thr

        if best_idx is not None:
            # Накапливаем важность признака (чем сильнее упал Джини, тем важнее)
            self.feature_importances_[best_idx] += 1

        return best_idx, best_thr

    def _build_tree(self, X, y, depth=0):
        num_samples_per_class = [np.sum(y == i) for i in np.unique(y)]
        predicted_class = np.unique(y)[np.argmax(num_samples_per_class)]

        # Считаем вероятности для этого узла
        counts = {c: np.sum(y == c) for c in np.unique(y)}
        total = len(y)
        probs = {c: counts.get(c, 0) / total for c in [0, 1]}

        if depth < self.max_depth:
            idx, thr = self._best_split(X, y)
            if idx is not None:
                indices_left = X[:, idx] <= thr
                left = self._build_tree(X[indices_left], y[indices_left], depth + 1)
                right = self._build_tree(X[~indices_left], y[~indices_left], depth + 1)
                return {'idx': idx, 'thr': thr, 'left': left, 'right': right, 'probs': probs}

        return {'label': predicted_class, 'probs': probs}

    def predict(self, X):
        X = convert_to_array(X)
        return np.array([self._traverse(x, self.tree_)['label'] for x in X])

    def predict_proba(self, X):
        X = convert_to_array(X)
        res = []
        for x in X:
            node = self._traverse(x, self.tree_)
            res.append([node['probs'].get(0, 0), node['probs'].get(1, 0)])
        return np.array(res)

    def _traverse(self, x, node):
        if 'label' in node:
            return node
        if x[node['idx']] <= node['thr']:
            return self._traverse(x, node['left'])
        return self._traverse(x, node['right'])