#0. Load Package
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["axes.unicode_minus"] = False

from IPython.display import display
# 导入sklearn梯度提升模型
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight


#####################1. Load Data######################
na_values = ["null", "NULL", "Null", "nan", "NaN", "", " "]
# The use of "na_values" is to convert these texts or characters into missing values when reading data using pd.read.scv
offline = pd.read_csv(r"D:\2-工作求职\2-阿里巴巴实习\O2O优惠券\offline_train.csv\offline_train.csv", na_values=na_values, nrows=None)
online = pd.read_csv(r"D:\2-工作求职\2-阿里巴巴实习\O2O优惠券\online_train.csv\online_train.csv", na_values=na_values, nrows=None)
test = pd.read_csv(r"D:\2-工作求职\2-阿里巴巴实习\O2O优惠券\offline_test.csv\offline_test.csv", na_values=na_values, nrows=None)

print("offline:", offline.shape)
print("online :", online.shape)
print("test   :", test.shape)

display(offline.head())
display(online.head())
display(test.head())


#####################2. Data Cleaning######################
# （1）Convert all dates to datetime format; distances to numeric values. The ID field remains unchanged as it is; do not forcibly convert it to int.
def clean_dates(df):
    df = df.copy()
    for col in ["Date_received", "Date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format="%Y%m%d", errors="coerce")
    if "Distance" in df.columns:
        df["Distance"] = pd.to_numeric(df["Distance"], errors="coerce")
    if "Action" in df.columns:
        df["Action"] = pd.to_numeric(df["Action"], errors="coerce")
    return df

offline = clean_dates(offline)
online = clean_dates(online)
test = clean_dates(test)

#（2）build label
label_data = offline[
    offline["Coupon_id"].notna() & offline["Date_received"].notna()
].copy()

label_data["days_to_use"] = (label_data["Date"] - label_data["Date_received"]).dt.days
label_data["label"] = label_data["days_to_use"].between(0, 15).astype(int)

print("The number of coupon samples available for modeling:", len(label_data))
print("15-day write-off rate:", round(label_data["label"].mean(), 4))

display(label_data[["User_id", "Merchant_id", "Coupon_id", "Date_received", "Date", "days_to_use", "label"]].head())


# （3）build variables
# The discount rate has two forms:
# - 0.8: Take a 20% discount directly
# - 150:20: If the total is 150 or more, subtract 20 from it
def add_discount_features(df):
    df = df.copy()
    s = df["Discount_rate"].astype("object")
    text = s.astype(str)

    is_missing = s.isna()
    is_manjian = s.notna() & text.str.contains(":", regex=False)

    df["discount_is_missing"] = is_missing.astype(int)
    df["discount_is_manjian"] = is_manjian.astype(int)
    df["discount_rate"] = np.nan
    df["discount_full"] = 0.0
    df["discount_minus"] = 0.0

    # 直接折扣，例如 0.8。
    direct_mask = s.notna() & ~is_manjian
    df.loc[direct_mask, "discount_rate"] = pd.to_numeric(text.loc[direct_mask], errors="coerce")

    # 满减，例如 150:20。
    if is_manjian.any():
        tmp = text.loc[is_manjian].str.split(":", expand=True)
        full = pd.to_numeric(tmp[0], errors="coerce")
        minus = pd.to_numeric(tmp[1], errors="coerce")
        df.loc[is_manjian, "discount_full"] = full
        df.loc[is_manjian, "discount_minus"] = minus
        df.loc[is_manjian, "discount_rate"] = (full - minus) / full.replace(0, np.nan)

    # discount_strength 越大，代表优惠力度越大。
    df["discount_strength"] = 1 - df["discount_rate"]
    df["discount_strength"] = df["discount_strength"].fillna(0)
    return df

label_data = add_discount_features(label_data)
test = add_discount_features(test)

display(label_data[["Discount_rate", "discount_is_manjian", "discount_rate", "discount_full", "discount_minus", "discount_strength"]].head())

#####################3. 数据可视化######################

# 可视化1--看不同距离下的优惠券核销率
def show_rate_by(df, col, min_count=50):
    """看某个字段不同取值下的核销率。样本太少的组先不展示，避免误判。"""
    out = (
        df.groupby(col)
        .agg(samples=("label", "size"), redeem_rate=("label", "mean"))
        .reset_index()
        .query("samples >= @min_count")
        .sort_values("redeem_rate", ascending=False)
    )
    return out

distance_rate = show_rate_by(label_data, "Distance", min_count=100)
display(distance_rate)

plt.figure(figsize=(8, 4))
plt.bar(distance_rate["Distance"].astype(str), distance_rate["redeem_rate"])
plt.title("不同距离下的优惠券核销率")
plt.xlabel("Distance：每档约 500 米")
plt.ylabel("15天内核销率")
plt.tight_layout()
plt.show()


# 可视化2--看优惠力度。这里用 qcut 分桶，比直接看连续值更直观。
tmp = label_data.copy()
tmp["discount_bucket"] = pd.qcut(
    tmp["discount_strength"].rank(method="first"),
    q=10,
    duplicates="drop",
)

discount_rate = (
    tmp.groupby("discount_bucket", observed=False)
    .agg(samples=("label", "size"), redeem_rate=("label", "mean"), avg_discount_strength=("discount_strength", "mean"))
    .reset_index()
)

display(discount_rate)

plt.figure(figsize=(9, 4))
plt.plot(range(1, len(discount_rate) + 1), discount_rate["redeem_rate"], marker="o")
plt.title("优惠力度分位与核销率")
plt.xlabel("优惠力度分位：越靠右优惠越大")
plt.ylabel("15天内核销率")
plt.tight_layout()
plt.show()


#####################4. 历史特征函数######################
# 核心原则：预测某个月的样本，只能用这个月之前的历史。

def safe_divide(a, b):
    return a / b.replace(0, np.nan)


def count_feature(df, keys, name):
    return df.groupby(keys).size().reset_index(name=name)


def build_history_features(offline_all, online_all, cutoff_date):
    """
    cutoff_date 是特征截止日。
    例如预测 2016-06 的样本，就只能用 2016-06-01 之前的数据做特征。
    """
    cutoff_date = pd.Timestamp(cutoff_date)

    # 线下历史：消费、领券、核销。
    hist_offline = offline_all.copy()
    hist_consume = hist_offline[hist_offline["Date"].notna() & (hist_offline["Date"] < cutoff_date)]
    hist_receive = hist_offline[
        hist_offline["Coupon_id"].notna()
        & hist_offline["Date_received"].notna()
        & (hist_offline["Date_received"] < cutoff_date)
    ].copy()

    # 只有观察窗口已经结束的历史领券，才能判断是否真的核销。
    matured_receive = hist_receive[hist_receive["Date_received"] <= cutoff_date - pd.Timedelta(days=15)].copy()
    matured_receive["used_in_15d"] = (
        (matured_receive["Date"] - matured_receive["Date_received"]).dt.days.between(0, 15)
    ).astype(int)

    user_feat = hist_receive.groupby("User_id").agg(
        user_coupon_received=("Coupon_id", "size"),
        user_avg_distance=("Distance", "mean"),
    ).reset_index()

    user_consume = count_feature(hist_consume, ["User_id"], "user_consume_count")
    user_used = matured_receive.groupby("User_id").agg(
        user_coupon_matured=("Coupon_id", "size"),
        user_coupon_used=("used_in_15d", "sum"),
    ).reset_index()

    user_feat = (
        user_feat
        .merge(user_consume, on="User_id", how="outer")
        .merge(user_used, on="User_id", how="outer")
    )
    user_feat["user_coupon_use_rate"] = safe_divide(
        user_feat["user_coupon_used"].fillna(0),
        user_feat["user_coupon_matured"].fillna(0),
    )

    merchant_feat = hist_receive.groupby("Merchant_id").agg(
        merchant_coupon_received=("Coupon_id", "size"),
        merchant_avg_distance=("Distance", "mean"),
    ).reset_index()

    merchant_consume = count_feature(hist_consume, ["Merchant_id"], "merchant_consume_count")
    merchant_used = matured_receive.groupby("Merchant_id").agg(
        merchant_coupon_matured=("Coupon_id", "size"),
        merchant_coupon_used=("used_in_15d", "sum"),
    ).reset_index()

    merchant_feat = (
        merchant_feat
        .merge(merchant_consume, on="Merchant_id", how="outer")
        .merge(merchant_used, on="Merchant_id", how="outer")
    )
    merchant_feat["merchant_coupon_use_rate"] = safe_divide(
        merchant_feat["merchant_coupon_used"].fillna(0),
        merchant_feat["merchant_coupon_matured"].fillna(0),
    )

    coupon_feat = matured_receive.groupby("Coupon_id").agg(
        coupon_matured_count=("Coupon_id", "size"),
        coupon_used_count=("used_in_15d", "sum"),
    ).reset_index()
    coupon_feat["coupon_use_rate"] = safe_divide(
        coupon_feat["coupon_used_count"],
        coupon_feat["coupon_matured_count"],
    )

    user_merchant_feat = hist_receive.groupby(["User_id", "Merchant_id"]).agg(
        um_coupon_received=("Coupon_id", "size"),
    ).reset_index()

    um_used = matured_receive.groupby(["User_id", "Merchant_id"]).agg(
        um_coupon_matured=("Coupon_id", "size"),
        um_coupon_used=("used_in_15d", "sum"),
    ).reset_index()

    user_merchant_feat = user_merchant_feat.merge(
        um_used, on=["User_id", "Merchant_id"], how="outer"
    )
    user_merchant_feat["um_coupon_use_rate"] = safe_divide(
        user_merchant_feat["um_coupon_used"].fillna(0),
        user_merchant_feat["um_coupon_matured"].fillna(0),
    )

    # 线上历史：点击、购买、领券。线上行为能反映用户活跃度。
    online_hist = online_all.copy()
    online_hist["event_date"] = online_hist["Date"].fillna(online_hist["Date_received"])
    online_hist = online_hist[online_hist["event_date"].notna() & (online_hist["event_date"] < cutoff_date)]

    online_user_feat = online_hist.groupby("User_id").agg(
        online_action_count=("Action", "size"),
        online_click_count=("Action", lambda x: (x == 0).sum()),
        online_buy_count=("Action", lambda x: (x == 1).sum()),
        online_coupon_count=("Action", lambda x: (x == 2).sum()),
    ).reset_index()
    online_user_feat["online_buy_rate"] = safe_divide(
        online_user_feat["online_buy_count"],
        online_user_feat["online_action_count"],
    )

    return {
        "user": user_feat,
        "merchant": merchant_feat,
        "coupon": coupon_feat,
        "user_merchant": user_merchant_feat,
        "online_user": online_user_feat,
    }


def add_time_features(df):
    df = df.copy()
    df["receive_month"] = df["Date_received"].dt.month
    df["receive_day"] = df["Date_received"].dt.day
    df["receive_weekday"] = df["Date_received"].dt.weekday
    df["receive_is_weekend"] = df["receive_weekday"].isin([5, 6]).astype(int)
    return df


def make_model_table(sample_df, cutoff_date, has_label=True):
    """把原始样本变成模型能用的表。"""
    sample_df = sample_df.copy()
    sample_df = add_discount_features(sample_df)
    sample_df = add_time_features(sample_df)

    feats = build_history_features(offline, online, cutoff_date)

    sample_df = sample_df.merge(feats["user"], on="User_id", how="left")
    sample_df = sample_df.merge(feats["merchant"], on="Merchant_id", how="left")
    sample_df = sample_df.merge(feats["coupon"], on="Coupon_id", how="left")
    sample_df = sample_df.merge(feats["user_merchant"], on=["User_id", "Merchant_id"], how="left")
    sample_df = sample_df.merge(feats["online_user"], on="User_id", how="left")

    # 同一批样本里，某个用户/商户/券出现次数也有信息量。
    sample_df["batch_user_count"] = sample_df.groupby("User_id")["User_id"].transform("size")
    sample_df["batch_merchant_count"] = sample_df.groupby("Merchant_id")["Merchant_id"].transform("size")
    sample_df["batch_coupon_count"] = sample_df.groupby("Coupon_id")["Coupon_id"].transform("size")

    return sample_df

#####################5. 构造训练集、验证集、测试集######################
# 这里用 3-5 月训练，6 月验证，7 月测试，比较接近真实的“用过去预测未来”。
# 训练集按月份滚动构造：4 月样本可以用 4 月前历史，5 月样本可以用 5 月前历史。
def month_slice(df, start, end):
    return df[
        (df["Date_received"] >= pd.Timestamp(start))
        & (df["Date_received"] < pd.Timestamp(end))
    ].copy()


train_parts = []
for start, end in [
    ("2016-03-01", "2016-04-01"),
    ("2016-04-01", "2016-05-01"),
    ("2016-05-01", "2016-06-01"),
]:
    one_month = month_slice(label_data, start, end)
    if len(one_month) == 0:
        continue
    train_parts.append(make_model_table(one_month, cutoff_date=start))

train_table = pd.concat(train_parts, ignore_index=True)

valid_raw = month_slice(label_data, "2016-06-01", "2016-07-01")
valid_table = make_model_table(valid_raw, cutoff_date="2016-06-01")
test_table = make_model_table(test, cutoff_date="2016-07-01", has_label=False)

print("train:", train_table.shape)
print("valid:", valid_table.shape)
print("test :", test_table.shape)


#####################6. 建模######################
#（1）. 选择特征
# 只拿数值列进模型；ID、日期、原始折扣字段不直接进模型。
drop_cols = {
    "User_id", "Merchant_id", "Coupon_id",
    "Discount_rate", "Date_received", "Date",
    "days_to_use", "label",
}

feature_cols = [
    c for c in train_table.select_dtypes(include=[np.number]).columns
    if c not in drop_cols
]

print("特征数量:", len(feature_cols))
print(feature_cols)

def fill_features(df):
    df = df.copy()
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    df[feature_cols] = df[feature_cols].fillna(0)
    return df

train_table = fill_features(train_table)
valid_table = fill_features(valid_table)
test_table = fill_features(test_table)

X_train = train_table[feature_cols]
y_train = train_table["label"].astype(int)

X_valid = valid_table[feature_cols]
y_valid = valid_table["label"].astype(int)



#（2）训练模型
# 如果 Notebook 环境里有 lightgbm，就用 LightGBM；没有的话，用 sklearn 自带的模型。这样代码在大多数环境里都能跑通。

try:
    from lightgbm import LGBMClassifier

    model = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=48,
        subsample=0.85,
        colsample_bytree=0.85,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model_name = "LightGBM"
except Exception:
    model = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        random_state=42,
    )
    model_name = "HistGradientBoosting"

sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)   # 为什么要加权，因为核销样本和未核销样本通常不平衡，如果不加权模型可能预测大多数为不核销

try:
    model.fit(X_train, y_train, sample_weight=sample_weight)   #尝试用带样本权重的方式训练模型。
except TypeError:
    model.fit(X_train, y_train)

print("model:", model_name)



#（3）验证集评估
valid_pred = model.predict_proba(X_valid)[:, 1]
valid_table["pred"] = valid_pred

overall_auc = roc_auc_score(y_valid, valid_pred)
ap_score = average_precision_score(y_valid, valid_pred)

print("Overall AUC:", round(overall_auc, 5))
print("Average Precision:", round(ap_score, 5))

def coupon_mean_auc(df):
    """天池评价更接近这个：每张券单独算 AUC，再取平均。"""
    scores = []
    for _, g in df.groupby("Coupon_id"):
        if g["label"].nunique() < 2:
            continue
        scores.append(roc_auc_score(g["label"], g["pred"]))
    return np.mean(scores)


mean_auc = coupon_mean_auc(valid_table)
print("Coupon Mean AUC:", round(mean_auc, 5))

# （4）分位提升表---使用验证集数据
# 这个比单纯 AUC 更业务化：如果只投放模型分最高的人群，核销率能提高多少？

valid_table["score_decile"] = pd.qcut(
    valid_table["pred"].rank(method="first", ascending=False),
    q=10,
    labels=False,
) + 1

lift_table = valid_table.groupby("score_decile").agg(
    samples=("label", "size"),
    avg_pred=("pred", "mean"),
    redeem_rate=("label", "mean"),
    positives=("label", "sum"),
).reset_index()

base_rate = valid_table["label"].mean()
lift_table["lift"] = lift_table["redeem_rate"] / base_rate
lift_table["cum_positives"] = lift_table["positives"].cumsum()
lift_table["cum_positive_share"] = lift_table["cum_positives"] / lift_table["positives"].sum()

display(lift_table)

plt.figure(figsize=(8, 4))
plt.plot(lift_table["score_decile"], lift_table["redeem_rate"], marker="o", label="分组实际核销率")
plt.axhline(base_rate, linestyle="--", color="gray", label="平均核销率")
plt.gca().invert_xaxis()
plt.title("模型分数分位与实际核销率")
plt.xlabel("分位：1 表示模型最看好的人群")
plt.ylabel("15天内核销率")
plt.legend()
plt.tight_layout()
plt.show()


#####################7. 测试集预测建模######################
#（1）特征重要性
if hasattr(model, "feature_importances_"):
    importance = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
else:
    # sklearn 的 HistGradientBoosting 没有内置 importance，这里先留空。
    importance = pd.DataFrame({
        "feature": feature_cols,
        "importance": np.nan,
    })

display(importance.head(20))

if importance["importance"].notna().any():
    top_imp = importance.head(20).sort_values("importance")
    plt.figure(figsize=(8, 7))
    plt.barh(top_imp["feature"], top_imp["importance"])
    plt.title("Top 20 特征重要性")
    plt.tight_layout()
    plt.show()


#（2）预测测试集并保存提交文件
test_pred = model.predict_proba(test_table[feature_cols])[:, 1]

submission = test[["User_id", "Coupon_id", "Date_received"]].copy()
submission["Date_received"] = submission["Date_received"].dt.strftime("%Y%m%d")
submission["Probability"] = test_pred

submission_path = "submission.csv"
submission.to_csv(submission_path, index=False, encoding="utf-8-sig")

print("提交文件已保存:", submission_path)
display(submission.head())


#（3） 保存中间结果
valid_table[[
    "User_id", "Merchant_id", "Coupon_id",
    "Discount_rate", "Distance", "Date_received",
    "label", "pred"
]].to_csv("validation_predictions.csv", index=False, encoding="utf-8-sig")

lift_table.to_csv("validation_lift_table.csv", index=False, encoding="utf-8-sig")
importance.to_csv("feature_importance.csv", index=False, encoding="utf-8-sig")

summary = {
    "model": model_name,
    "train_rows": int(len(train_table)),
    "valid_rows": int(len(valid_table)),
    "test_rows": int(len(test_table)),
    "positive_rate_train": float(y_train.mean()),
    "positive_rate_valid": float(y_valid.mean()),
    "overall_auc": float(overall_auc),
    "coupon_mean_auc": float(mean_auc),
    "average_precision": float(ap_score),
}

pd.Series(summary).to_csv("model_summary.csv", encoding="utf-8-sig")
display(pd.Series(summary))

print(f"""
本次模型使用 {model_name} 对 O2O 优惠券 15 天内核销概率进行预测。
训练集样本数为 {len(train_table):,}，验证集样本数为 {len(valid_table):,}。
验证集 Overall AUC 为 {overall_auc:.4f}，按优惠券分组的平均 AUC 为 {mean_auc:.4f}。

从业务角度看，模型分数最高的人群应优先进入发券池；
但最终是否投放，还应结合优惠券成本、商户毛利、用户价值和触达成本一起判断。
""")