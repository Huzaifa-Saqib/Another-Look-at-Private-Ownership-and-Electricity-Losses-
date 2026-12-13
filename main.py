import pandas as pd
import numpy as np
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_breusch_godfrey
from csdid.att_gt import ATTgt
import warnings
warnings.filterwarnings("ignore")
from diff_diff import BaconDecomposition
np.random.seed(123)


df = pd.read_csv("main.csv")
print(df.columns)
print(df.shape)

p99 = df['inflation'].quantile(0.99)
df.loc[df['inflation'] > p99, 'inflation'] = p99
cols = ["losses", "inflation", "trade", "ln_gdp"]
df = df.dropna(subset=cols)

print(df.shape)
print(df.describe())

vars_summ = ["losses", "elec_cons", "inflation", "trade",
             "gdp_pcap", "urban_pop",
             "Control_of_Corruption", "Regulatory_Quality",
             "ln_gdp", "ln_elec_cons"]

summary = pd.DataFrame({
    "N":        df[vars_summ].count(),
    "Mean":     df[vars_summ].mean(),
    "Median":   df[vars_summ].median(),
    "SD":       df[vars_summ].std(),
    "Min":      df[vars_summ].min(),
    "Max":      df[vars_summ].max(),
    "Missing":   df[vars_summ].isna().mean()*100  
}).round(3)

summary.index.name = "Variable"
print(summary)

df_2 = df.groupby("Country", as_index=False)["losses"].mean()
df_2_sorted = df_2.sort_values(by="losses", ascending=True)

least_losses = df_2_sorted.head(5)
least_losses["Category"] = "Least Losses"
most_losses = df_2_sorted.tail(5)
most_losses["Category"] = "Most Losses"
combined = pd.concat([least_losses, most_losses])
sns.barplot(
    data=combined,
    x="losses",
    y="Country",
    hue="Category",
    palette={"Least Losses": "darkgreen", "Most Losses": "darkred"},
)
plt.title("Countries By Least and Most T&D Losses")
plt.xlabel("Electricity T&D Losses")
plt.ylabel("Countries")
plt.legend(title="Group")
plt.show()
plt.close()

sns.regplot(
    data=df,
    x= "ln_gdp",
    y= "losses",
    scatter_kws={"alpha": 0.3},
    line_kws={"color": "red"}
)
plt.title("T&D Losses vs. Log GDP")
plt.xlabel("Log GDP")
plt.ylabel("T&D Losses (%)")
plt.grid(True, alpha=0.3)
plt.show()
plt.close()

sns.histplot(
    data=df["losses"],
    bins=40,
    kde=True
)
plt.title('Distribution of T&D Losses')
plt.xlabel('T&D Losses')
plt.ylabel('Frequency')
plt.legend()
plt.show()
plt.close()

df = df.sort_values(["Country", "Year"]).copy()

for col in ["Control_of_Corruption", "Regulatory_Quality"]:
    df[col] = (df.groupby("Country")[col]
                 .transform(lambda s: s.interpolate(method="linear", limit=2)))

gov_n = df.groupby("Country")["Control_of_Corruption"].count()
df = df[df["Country"].isin(gov_n[gov_n >= 10].index)].copy()
print(df['Control_of_Corruption'].notna().sum(), df['Country'].nunique())

df = df.set_index(["Country", "Year"])
Y = df["losses"]
X = sm.add_constant(df[["D_Divestiture", "D_Management_Lease", "D_Concession",
          "ln_gdp", "ln_elec_cons", "urban_pop", "inflation", "trade"]])
print(len(df), df.index.get_level_values('Country').nunique())

ols = PanelOLS(Y, X, entity_effects = False, time_effects= False)
res_ols = ols.fit(cov_type="clustered", cluster_entity = True)

print("--- Pooled OLS ---")
print(res_ols.summary.tables[1])

X_vars = ["D_Divestiture", "D_Management_Lease", "D_Concession",
          "ln_gdp", "ln_elec_cons", "urban_pop", "inflation", "trade"]

d = df.dropna(subset=["losses"] + X_vars).copy()
Xc = sm.add_constant(d[X_vars])

vif = pd.DataFrame({
    "Variable": X_vars,
    "VIF": [variance_inflation_factor(Xc.values, i + 1)
            for i in range(len(X_vars))]
}).round(2)

print("--- VIF ---")
print(vif.to_string(index=False))

ols = sm.OLS(d["losses"], Xc).fit()

bp_stat, bp_p, _, _ = het_breuschpagan(ols.resid, Xc)
print(f"\nBreusch-Pagan:        LM = {bp_stat:.2f} , p = {bp_p:.4f}")

bg_stat, bg_p, _, _ = acorr_breusch_godfrey(ols, nlags=1)
print(f"Breusch-Godfrey(lag1): LM = {bg_stat:.2f} , p = {bg_p:.4f}")

fe_base = PanelOLS(Y, X, entity_effects = True, time_effects= True)
res_fe_base = fe_base.fit(cov_type="clustered", cluster_entity = True)

print("--- Baseline Fixed Effects ---")
print(res_fe_base.summary.tables[1])

df["gov_c"] = df["Control_of_Corruption"] - df["Control_of_Corruption"].mean()
df["D_Div_x_gov"]   = df["D_Divestiture"]      * df["gov_c"]
df["D_Mgmt_x_gov"]  = df["D_Management_Lease"] * df["gov_c"]
df["D_Conc_x_gov"]  = df["D_Concession"]       * df["gov_c"]

X_main_vars = ["D_Divestiture", "D_Management_Lease", "D_Concession",
           "gov_c",
           "D_Div_x_gov", "D_Mgmt_x_gov", "D_Conc_x_gov",
           "ln_gdp", "ln_elec_cons", "urban_pop", "inflation", "trade"]

df_main = df.dropna(subset=["losses"] + X_main_vars).copy()
print(len(df_main), df_main.index.get_level_values('Country').nunique())

Y_main = df_main["losses"]
X_main = sm.add_constant(df_main[X_main_vars])

fe = PanelOLS(Y_main, X_main, entity_effects = True, time_effects= True)
res_fe = fe.fit(cov_type="clustered", cluster_entity = True)

print("--- Fixed Effects ---")
print(res_fe.summary.tables[1])

d = df.reset_index()
d = d[d.First_Management_Lease.isna() & d.First_Concession.isna()].copy()
d = d[['Country Code', 'Year', 'losses', 'D_Divestiture']].dropna()
d = d[d.Year.between(1993, 2023)]

n_years = d.Year.nunique()
d = d[d.groupby('Country Code').Year.transform('nunique') == n_years]

first_treat = (
    d.loc[d['D_Divestiture'] == 1]
    .groupby('Country Code')['Year']
    .min()
)
d['first_treat'] = d['Country Code'].map(first_treat).fillna(0).astype(int)

d = d[(d.first_treat == 0) | (d.first_treat > d.Year.min())]

assert d.groupby('Country Code').size().nunique() == 1

print("Countries:", d['Country Code'].nunique())
print("Treated:", (d.groupby('Country Code').first_treat.first() > 0).sum())
print("Never treated:", (d.groupby('Country Code').first_treat.first() == 0).sum())
print(d.groupby('Country Code').first_treat.first().value_counts().sort_index())

bacon = BaconDecomposition()
res = bacon.fit(
    d,
    outcome='losses',
    unit='Country Code',
    time='Year',
    first_treat='first_treat',
)

res.print_summary()

TREATMENTS = {
    "g_div": "D_Divestiture",
    "g_mgmt": "D_Management_Lease",
    "g_conc": "D_Concession",
}

panel = df.reset_index().sort_values(["Country", "Year"]).copy()

ever_treated = panel.groupby("Country")[list(TREATMENTS.values())].max()
multi_type = ever_treated.index[ever_treated.sum(axis=1) > 1].tolist()

print(f"Multi-type countries dropped ({len(multi_type)}): {multi_type}")

panel = panel[~panel["Country"].isin(multi_type)].copy()
panel["country_id"] = panel["Country"].astype("category").cat.codes

for g_col, d_col in TREATMENTS.items():
    first_year = panel[panel[d_col] == 1].groupby("Country")["Year"].min()
    panel[g_col] = panel["Country"].map(first_year).fillna(0).astype(int)

print(f"\nAnalysis panel: {len(panel)} obs | {panel['Country'].nunique()} countries")


def run_csdid(g_col, label, covs=True):
    sample = panel.copy()

    other_treatments = [d for g, d in TREATMENTS.items() if g != g_col]
    treated_by_other = sample.groupby("Country")[other_treatments].max().sum(axis=1) > 0
    sample = sample[~sample["Country"].isin(treated_by_other.index[treated_by_other])]

    sample = sample.dropna(subset=[
    "losses",
    "ln_gdp",
    "ln_elec_cons",
    "urban_pop",
    "inflation",
    "trade"
])

    first_obs = sample.groupby("Country")["Year"].transform("min")
    sample = sample[~((sample[g_col] > 0) & (sample[g_col] <= first_obs))]

    n_treated = sample.loc[sample[g_col] > 0, "Country"].nunique()
    n_never = sample.loc[sample[g_col] == 0, "Country"].nunique()
 
    print(f"\n{'=' * 60}")
    print(f"{label}: {len(sample)} obs | {n_treated} treated | {n_never} never-treated")
    print(f"{'=' * 60}")

    print("Cohort sizes:\n", sample[sample[g_col] > 0].groupby(g_col)["Country"].nunique())

    att = ATTgt(
        yname="losses",
        tname="Year",
        idname="country_id",
        gname=g_col,
        xformla= " ~ ln_gdp + ln_elec_cons + urban_pop + inflation + trade",
        data=sample,
        control_group="notyettreated",
        panel=True,
        allow_unbalanced_panel=True,
        cband=True,
        biters=1000,
    )

    att.fit(est_method="reg", bstrap=True)

    print("\n--- Overall ATT (simple) ---")
    att.aggte(typec="simple", na_rm=True)

    print("\n--- Event study (-10 to +15 years) ---")
    att.aggte(typec="dynamic", min_e=-10, max_e=15, na_rm=True)
    
    _show = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        att.plot_aggte()
    finally:
        plt.show = _show

    plt.title(f"{label}: Event-study estimates")
    plt.show()
    plt.close()

    return att, sample

att_div, s_div = run_csdid("g_div", "Divestiture")
att_mgmt, _ = run_csdid("g_mgmt", "Management Lease")
att_conc, _ = run_csdid("g_conc", "Concession")

s = s_div.set_index(["Country", "Year"])

covs_list = ["ln_gdp", "ln_elec_cons", "urban_pop", "inflation", "trade"]

X1 = sm.add_constant(s[["D_Divestiture"] + covs_list])
twfe_cov = PanelOLS(s["losses"], X1, entity_effects=True, time_effects=True).fit(
    cov_type="clustered", cluster_entity=True)

print("--- TWFE, Divestiture Only ---")
print(twfe_cov.summary.tables[1])
print("N obs:", twfe_cov.nobs, "| countries:", twfe_cov.entity_info["total"])

first_gov = (
    panel.dropna(subset=["Control_of_Corruption"])
         .sort_values("Year")
         .groupby("Country")["Control_of_Corruption"]
         .first()
)

gov_median = first_gov.median()

panel["high_gov"] = (panel["Country"].map(first_gov) >= gov_median).astype(int)

full_panel = panel.copy()

split_results = []

for g_col, label in [("g_div", "Divestiture"),
                     ("g_mgmt", "Management Lease"),
                     ("g_conc", "Concession")]:

    group_res = {}

    for grp, name in [(1, "High CC"), (0, "Low CC")]:

        panel = full_panel[full_panel["high_gov"] == grp].copy()

        try:
            att, _ = run_csdid(g_col, f"{label} - {name}")
            res = att.aggte(typec="simple", na_rm=True).atte
            group_res[name] = (res["overall_att"], float(np.ravel(res["overall_se"])[0]))
        except Exception as e:
            print(f"{label} - {name}: could not estimate ({e})")
            group_res[name] = (np.nan, np.nan)

    panel = full_panel.copy()

    a_high, s_high = group_res["High CC"]
    a_low, s_low = group_res["Low CC"]

    diff = a_high - a_low
    se_diff = np.sqrt(s_high**2 + s_low**2)
    z = diff / se_diff

    split_results.append({
        "Contract": label,
        "ATT_high": a_high,
        "SE_high": s_high,
        "ATT_low": a_low,
        "SE_low": s_low,
        "Difference": diff,
        "z": z,
    })

split_df = pd.DataFrame(split_results).round(3)

print("\n" + "=" * 60)
print(f"Governance split at median baseline Control of Corruption = {gov_median:.3f}")
print("=" * 60)
print(split_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(len(split_df))
width = 0.35

ax.bar(x - width/2, split_df["ATT_high"], width,
       yerr=1.96 * split_df["SE_high"], capsize=5,
       label="High CC", color="darkgreen")

ax.bar(x + width/2, split_df["ATT_low"], width,
       yerr=1.96 * split_df["SE_low"], capsize=5,
       label="Low CC", color="darkred")

ax.axhline(0, color="black", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(split_df["Contract"])
ax.set_ylabel("ATT on T&D losses (pp)")
ax.set_title("CSDiD effects by CC level")
ax.legend()

plt.tight_layout()
plt.show()


first_reg = (
    panel.dropna(subset=["Regulatory_Quality"])
         .sort_values("Year")
         .groupby("Country")["Regulatory_Quality"]
         .first()
)

reg_median = first_reg.median()

panel["high_reg"] = (panel["Country"].map(first_reg) >= reg_median).astype(int)

full_panel = panel.copy()

reg_results = []

for g_col, label in [("g_div", "Divestiture"),
                     ("g_mgmt", "Management Lease"),
                     ("g_conc", "Concession")]:

    group_res = {}

    for grp, name in [(1, "High RegQual"), (0, "Low RegQual")]:

        panel = full_panel[full_panel["high_reg"] == grp].copy()

        try:
            att, _ = run_csdid(g_col, f"{label} - {name}")
            res = att.aggte(typec="simple", na_rm=True).atte
            group_res[name] = (float(np.ravel(res["overall_att"])[0]),
                               float(np.ravel(res["overall_se"])[0]))
        except Exception as e:
            print(f"{label} - {name}: could not estimate ({e})")
            group_res[name] = (np.nan, np.nan)

    panel = full_panel.copy()

    a_high, s_high = group_res["High RegQual"]
    a_low,  s_low  = group_res["Low RegQual"]

    diff = a_high - a_low
    se_diff = np.sqrt(s_high**2 + s_low**2)
    z = diff / se_diff

    reg_results.append({
        "Contract": label,
        "ATT_high": a_high,
        "SE_high": s_high,
        "ATT_low": a_low,
        "SE_low": s_low,
        "Difference": diff,
        "z": z,
    })

reg_df = pd.DataFrame(reg_results).round(3)

print("\n" + "=" * 60)
print(f"RegQual split at median baseline Regulatory Quality = {reg_median:.3f}")
print("=" * 60)
print(reg_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 5))

x = np.arange(len(reg_df))
width = 0.35

ax.bar(x - width/2, reg_df["ATT_high"], width,
       yerr=1.96 * reg_df["SE_high"], capsize=5,
       label="High regulatory quality", color="darkgreen")

ax.bar(x + width/2, reg_df["ATT_low"], width,
       yerr=1.96 * reg_df["SE_low"], capsize=5,
       label="Low regulatory quality", color="darkred")

ax.axhline(0, color="black", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(reg_df["Contract"])
ax.set_ylabel("ATT on T&D losses (pp)")
ax.set_title("CSDiD effects by regulatory quality level")
ax.legend()

plt.tight_layout()
plt.show()
plt.close()

panel_any = df.reset_index().sort_values(["Country", "Year"]).copy()
panel_any["D_Any"] = panel_any[list(TREATMENTS.values())].max(axis=1)
panel_any["country_id"] = panel_any["Country"].astype("category").cat.codes

first_any = panel_any[panel_any["D_Any"] == 1].groupby("Country")["Year"].min()
panel_any["g_any"] = panel_any["Country"].map(first_any).fillna(0).astype(int)

sample_any = panel_any.dropna(subset=[
    "losses",
    "ln_gdp",
    "ln_elec_cons",
    "urban_pop",
    "inflation",
    "trade"
])
first_obs_any = sample_any.groupby("Country")["Year"].transform("min")
sample_any = sample_any[~((sample_any["g_any"] > 0) & (sample_any["g_any"] <= first_obs_any))]

n_treated_any = sample_any.loc[sample_any["g_any"] > 0, "Country"].nunique()
n_never_any = sample_any.loc[sample_any["g_any"] == 0, "Country"].nunique()

print(f"\n{'=' * 60}")
print(f"Any private participation: {len(sample_any)} obs | {n_treated_any} treated | {n_never_any} never-treated")
print(f"{'=' * 60}")
print("Cohort sizes:\n", sample_any[sample_any["g_any"] > 0].groupby("g_any")["Country"].nunique())

att_any = ATTgt(
    yname="losses",
    tname="Year",
    idname="country_id",
    gname="g_any",
    xformla=" ~ ln_gdp + ln_elec_cons + urban_pop + inflation + trade",
    data=sample_any,
    control_group="notyettreated",
    panel=True,
    allow_unbalanced_panel=True,
    cband=True,
    biters=1000,
)

att_any.fit(est_method="reg", bstrap=True)

print("\n--- Overall ATT (simple) ---")
att_any.aggte(typec="simple", na_rm=True)

print("\n--- Event study (-10 to +15 years) ---")
att_any.aggte(typec="dynamic", min_e=-10, max_e=15, na_rm=True)

_show = plt.show
plt.show = lambda *args, **kwargs: None
try:
    att_any.plot_aggte()
finally:
    plt.show = _show

plt.title("Any Private Participation: Event-study estimates")
plt.show()
plt.close()