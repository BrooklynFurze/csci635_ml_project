# evaluation shared by every text representation we compare (bag of words, tf-idf, and their lemmatized versions)
#
# review_score is 1 (positive) / -1 (negative) and ~82% of reviews are positive, so accuracy
# alone is misleading: always guessing "positive" already gets ~82% accuracy.
# macro F1 is the main metric: it averages the F1 of the positive and negative class equally,
# so a model only scores well if it actually catches the negative reviews too.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, confusion_matrix,ConfusionMatrixDisplay)

NEGATIVE, POSITIVE = -1, 1


def compute_metrics(y_true, y_pred, y_score):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        # average of the recall on each class (0.5 = no better than always guessing one class)
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        # how well the minority class (negative reviews) is handled
        "neg_precision": precision_score(y_true, y_pred, pos_label=NEGATIVE, zero_division=0),
        "neg_recall": recall_score(y_true, y_pred, pos_label=NEGATIVE),
        # threshold-free: how well the model ranks positive reviews above negative ones (0.5 = random)
        "roc_auc": roc_auc_score(y_true, y_score),
    }


def predict(model, X):
    # y_score = predicted probability that the review is positive (needed for ROC AUC)
    y_score = model.predict_proba(X)[:, list(model.classes_).index(POSITIVE)]
    return model.predict(X), y_score


def cross_validate(vectorize, model, X, y, n_splits=5, seed=42):
    # vectorize(train_texts, val_texts) is re-fit on each training fold so the validation
    # fold's words / idf weights never leak into training.
    # same seed -> same folds for every method, so per-fold scores can be compared side by side
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    for train_idx, val_idx in folds.split(X, y):
        X_tr, X_val = vectorize(X.iloc[train_idx], X.iloc[val_idx])
        fold_model = clone(model).fit(X_tr, y.iloc[train_idx])
        scores.append(compute_metrics(y.iloc[val_idx], *predict(fold_model, X_val)))
    return pd.DataFrame(scores)


def test_evaluate(vectorize, model, X_train, X_test, y_train, y_test):
    X_tr, X_te = vectorize(X_train, X_test)
    final_model = clone(model).fit(X_tr, y_train)
    y_pred, y_score = predict(final_model, X_te)
    cm = confusion_matrix(y_test, y_pred, labels=[NEGATIVE, POSITIVE])
    return compute_metrics(y_test, y_pred, y_score), cm


def compare_methods(methods, y_train, y_test):
    # methods: list of (name, vectorize function, classifier, train texts, test texts) -- each method
    # brings its own texts so raw and lemmatized versions of the same split can sit in one table
    # CV on the training set compares the methods (mean ± std shows whether a gap is bigger than
    # fold-to-fold noise); the held-out test set is only used once per method, for the final numbers
    cv_summary, cv_f1, test_scores, matrices = {}, {}, {}, {}
    cv_res = {}
    for name, vectorize, model, X_train, X_test in methods:
        print(f"evaluating {name}...")
        cv = cross_validate(vectorize, model, X_train, y_train)
        cv_res[name] = cv
        cv_summary[name] = cv.mean().map("{:.4f}".format) + " ± " + cv.std().map("{:.4f}".format)
        cv_f1[name] = cv["macro_f1"]
        test_scores[name], matrices[name] = test_evaluate(vectorize, model, X_train, X_test, y_train, y_test)

    test_table = pd.DataFrame(test_scores).T
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\n=== 5-fold CV on the training set (mean ± std) ===")
        print(pd.DataFrame(cv_summary).T)
        
        # plot the summary data
        metrics = ["accuracy", "balanced_acc", "macro_f1", "neg_precision", "neg_recall", "roc_auc"]
        means = pd.DataFrame({
            name: cv[metrics].mean()
            for name, cv in cv_res.items()
        })
        stds = pd.DataFrame({
            name: cv[metrics].std()
            for name, cv in cv_res.items()
        })
        
        idx = np.arange(len(means))
        fig,ax = plt.subplots(3,1,figsize = (13,6),layout='constrained')
        width = 0.2
        x = np.arange(len(metrics))
        prop_cycle = plt.rcParams['axes.prop_cycle']
        colors = prop_cycle.by_key()['color']
        for i,name in enumerate(means.columns):
            offset = (i-4/2) * width
            b = ax[0].bar(
                x * 1.25 + offset,
                means[name].values,
                width,
                yerr=stds[name].values,
                color=colors[i % len(colors)],
                capsize=4,
                label=name,               
                )
            ax[0].bar_label(b,padding=3,fmt="%.4f",fontsize=7)
            
        ax[0].set_ylabel("Score")
        ax[0].set_xticks(idx * 1.25)
        ax[0].set_xticklabels(metrics)
        ax[0].set_title("5-Fold CV Performance (Mean)")
        ax[0].set_ylim(0, 1)
        ax[0].legend()
        
        
        print("\n=== macro F1 per CV fold (same folds for every method) ===")
        print(pd.DataFrame(cv_f1).round(4))
        x_folds = np.arange(5)
        for i,name in enumerate(means.columns):
            offset = (i-4/2) * width
            b = ax[1].bar(
                x_folds * 1.25 + offset,
                cv_f1[name],
                width,
                color=colors[i % len(colors)],
                capsize=4,
                label=name,    
            )
            ax[1].bar_label(b,padding=3,fmt="%.4f",fontsize=7)
            
        ax[1].set_ylabel("Macro F1")
        ax[1].set_xticks(x_folds * 1.25)
        ax[1].set_xticklabels([i + 1 for i in x_folds])
        ax[1].set_title("macro F1 per CV fold (same folds for every method)")
        ax[1].set_ylim(0, 1)
        ax[1].legend()
        
        print("\n=== held-out test set ===")
        print(test_table.round(4))
        x_heldout = np.arange(6)
        for i,name in enumerate(test_table.index):
            offset = (i-4/2) * width
            b = ax[2].bar(
                x_heldout * 1.25 + offset,
                test_table.loc[name,metrics],
                width,
                color=colors[i % len(colors)],
                capsize=4,
                label=name,    
            )
            ax[2].bar_label(b,padding=3,fmt="%.4f",fontsize=7)
        ax[2].set_ylabel("Score")
        ax[2].set_xticks(x_heldout * 1.25)
        ax[2].set_xticklabels(metrics)
        ax[2].set_title("held-out test set")
        ax[2].set_ylim(0, 1)
        ax[2].legend()
    fig.align_ylabels(ax)
    plt.show()
    
    fig,ax = plt.subplots(2,3,figsize = (13,6),layout='constrained')
    ax = ax.flatten()
    for i,(name, cm) in enumerate(matrices.items()):
        print(f"\nconfusion matrix on test set: {name}")
        print(pd.DataFrame(cm, index=["true neg", "true pos"], columns=["pred neg", "pred pos"]))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Negative", "Positive"])
        disp.plot(ax=ax[i],cmap="Blues")
        ax[i].set_title(name)
    ax[5].set_visible(False)
    plt.show()
    return test_table
