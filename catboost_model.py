from catboost import CatBoostRegressor


def make_catboost(categorical_features, random_state):
    # Марку и модель передаю как категории, год и пробег остаются числами.
    return CatBoostRegressor(
        cat_features=categorical_features,
        loss_function="MAE",
        iterations=600,
        depth=6,
        learning_rate=0.05,
        random_seed=random_state,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
