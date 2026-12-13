import numpy as np
import pandas as pd

wdi = pd.read_excel('wdi.xlsx')

wdi = wdi.melt(
    id_vars=['Country Name', 'Country Code', 'Series Code'],
    var_name='Year', 
    value_name='Value',
)
wdi['Year'] = pd.to_numeric(
    wdi['Year'].astype(str).str.extract(r'(\d{4})')[0], errors='coerce'
)
wdi = wdi.dropna(subset=['Year'])
wdi['Year'] = wdi['Year'].astype(int)
wdi['Value'] = pd.to_numeric(wdi['Value'], errors='coerce')

df = wdi.pivot_table(
    index=['Country Name', 'Country Code', 'Year'],
    columns='Series Code',
    values='Value',
).reset_index()

df = df.rename(
    columns={
        'EG.ELC.LOSS.ZS': 'losses',
        'EG.USE.ELEC.KH.PC': 'elec_cons',
        'FP.CPI.TOTL.ZG': 'inflation',
        'NE.TRD.GNFS.ZS': 'trade',
        'NY.GDP.PCAP.KD': 'gdp_pcap',
        'SP.URB.TOTL.IN.ZS': 'urban_pop',
        'Country Name': 'Country',
    }
)
df['Country'] = df['Country'].str.strip()
df.columns.name = None

ppi = pd.read_excel('ppi.xlsx')
ppi['Year'] = pd.to_numeric(ppi['Financial closure year'], errors='coerce')
ppi = ppi.dropna(subset=['Year'])

country_map = {
    "Côte d'Ivoire": "Cote d'Ivoire",
    'Egypt': 'Egypt, Arab Rep.',
    'Gambia': 'Gambia, The',
    'Iran': 'Iran, Islamic Rep.',
    'Kyrgyzstan': 'Kyrgyz Republic',
    'Laos': 'Lao PDR',
    'Macedonia': 'North Macedonia',
    'Macedonia, FYR': 'North Macedonia',
    'Russia': 'Russian Federation',
    'Slovakia': 'Slovak Republic',
    'Syria': 'Syrian Arab Republic',
    'Turkey': 'Turkiye',
    'Türkiye': 'Turkiye',
    'Venezuela': 'Venezuela, RB',
    'Vietnam': 'Viet Nam',
    'Yemen': 'Yemen, Rep.',
    'São Tomé and Principe': 'Sao Tome and Principe',
    'São Tomé and Príncipe': 'Sao Tome and Principe',
}
ppi['Country'] = ppi['Country'].astype(str).str.strip().replace(country_map)

name_to_code = df.drop_duplicates('Country').set_index('Country')['Country Code']
ppi['Country Code'] = ppi['Country'].map(name_to_code)
unmatched = sorted(ppi.loc[ppi['Country Code'].isna(), 'Country'].unique())
if unmatched:
  raise ValueError(f'PPI countries not matched to WDI: {unmatched}')

ppi_countries = set(ppi['Country Code'])

high_income = {
    'ABW', 'AND', 'ARE', 'ATG', 'AUS', 'AUT', 'BEL', 'BGR', 'BHR', 'BHS',
    'BMU', 'BRB', 'BRN', 'CAN', 'CHE', 'CHI', 'CHL', 'CRI', 'CUW', 'CYM',
    'CYP', 'CZE', 'DEU', 'DNK', 'ESP', 'EST', 'FIN', 'FRA', 'FRO', 'GBR',
    'GIB', 'GRC', 'GRL', 'GUM', 'GUY', 'HKG', 'HRV', 'HUN', 'IMN', 'IRL',
    'ISL', 'ISR', 'ITA', 'JPN', 'KNA', 'KOR', 'KWT', 'LIE', 'LTU', 'LUX',
    'LVA', 'MAC', 'MAF', 'MCO', 'MLT', 'MNP', 'NCL', 'NLD', 'NOR', 'NRU',
    'NZL', 'OMN', 'PAN', 'PLW', 'POL', 'PRI', 'PRT', 'PYF', 'QAT', 'ROU',
    'RUS', 'SAU', 'SGP', 'SMR', 'SVK', 'SVN', 'SWE', 'SXM', 'SYC', 'TCA',
    'TTO', 'TWN', 'URY', 'USA', 'VGB', 'VIR',
}

dropped_countries = df[
    df['Country Code'].isin(high_income)
][['Country', 'Country Code']].drop_duplicates().sort_values('Country')

print("\n--- High-Income Countries Dropped ---")
print(dropped_countries.to_string(index=False))
print(f"\nTotal countries dropped: {len(dropped_countries)}")

ppi = ppi[~ppi['Country Code'].isin(high_income)].copy()
df = df[~df['Country Code'].isin(high_income)].copy()
ppi = ppi[ppi['Subsector'].astype(str).str.contains('Electricity')]

contract_map = {
    'Divestiture': 'Divestiture',
    'Management and lease contract': 'Management_Lease',
    'Brownfield': 'Concession',
}
ppi['Contract_Type'] = ppi['Type of PPI'].astype(str).str.strip().map(contract_map)
ppi = ppi.dropna(subset=['Contract_Type'])

ppi = ppi[
    ppi['Segment'].astype(str).str.lower().str.contains('distribution|transmission')
]

project_counts = (
    ppi.groupby(['Country', 'Contract_Type'])
    .size()
    .unstack('Contract_Type', fill_value=0)
    .reindex(columns=['Divestiture', 'Management_Lease', 'Concession'], fill_value=0)
)

project_counts['Total'] = project_counts.sum(axis=1)
project_counts = project_counts.sort_values('Total', ascending=False)

print(project_counts)
print(project_counts.sum())
print((project_counts['Total'] == 1).sum(), "countries with exactly 1 project")

first_year = (
    ppi.groupby(['Country Code', 'Contract_Type'])['Year']
    .min()
    .unstack('Contract_Type')
    .reindex(columns=['Divestiture', 'Management_Lease', 'Concession'])
    .reset_index()
)
first_year.columns.name = None
first_year = first_year.rename(
    columns={
        'Divestiture': 'First_Divestiture',
        'Management_Lease': 'First_Management_Lease',
        'Concession': 'First_Concession',
    }
)

df = pd.merge(df, first_year, on='Country Code', how='left')

for kind in ['Divestiture', 'Management_Lease', 'Concession']:
  col = 'First_' + kind
  df['D_' + kind] = ((df['Year'] >= df[col]) & df[col].notna()).astype(int)

wgi = pd.read_csv('wgi.csv')
wgi.columns = wgi.columns.str.strip()

wgi_sub = wgi[
    (wgi['INDICATOR'].str.strip().isin(['GOV_WGI_CC', 'GOV_WGI_RQ']))
    & (wgi['COMP_BREAKDOWN_1'].str.strip() == 'WGI_EST')
].copy()

wgi_sub['Country Code'] = wgi_sub['REF_AREA'].str.strip()
wgi_sub['Indicator_Name'] = (
    wgi_sub['INDICATOR']
    .str.strip()
    .map({
        'GOV_WGI_CC': 'Control_of_Corruption',
        'GOV_WGI_RQ': 'Regulatory_Quality',
    })
)

year_cols = [c for c in wgi_sub.columns if c.isdigit()]
wgi_melted = wgi_sub.melt(
    id_vars=['Country Code', 'Indicator_Name'],
    value_vars=year_cols,
    var_name='Year',
    value_name='Value',
)
wgi_melted['Year'] = pd.to_numeric(wgi_melted['Year'], errors='coerce').astype(int)
wgi_melted['Value'] = pd.to_numeric(wgi_melted['Value'], errors='coerce')

wgi_final = wgi_melted.pivot_table(
    index=['Country Code', 'Year'], columns='Indicator_Name', values='Value'
).reset_index()
wgi_final.columns.name = None

df = pd.merge(df, wgi_final, on=['Country Code', 'Year'], how='left')

df.loc[(df['Country Code'] == 'VEN') & (df['trade'] == 0), 'trade'] = np.nan
df.loc[
    (df['Country Code'].isin(['SSD', 'KHM', 'LAO'])) & (df['elec_cons'] == 0),
    'elec_cons',
] = np.nan
df.loc[(df['Country Code'] == 'BWA') & (df['losses'] == 0), 'losses'] = np.nan

df['ln_gdp'] = np.log(df['gdp_pcap'].where(df['gdp_pcap'] > 0))
df['ln_elec_cons'] = np.log(df['elec_cons'].where(df['elec_cons'] > 0))

valid_countries = df.groupby('Country Code')['losses'].count()
keep_codes = valid_countries[valid_countries > 0].index
df = df[df['Country Code'].isin(keep_codes)].copy()

df = df.sort_values(['Country Code', 'Year']).reset_index(drop=True)
df.to_csv('main.csv', index=False)

