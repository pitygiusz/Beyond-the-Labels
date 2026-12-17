"""Build data/processed/<name>/ for twelve datasets first published after Jev 1.13 (17 September 2026).

    python preprocess/build_new.py                 # download missing raw files, build all
    python preprocess/build_new.py tokyo steam     # selected ones

Raw files come from Kaggle (no login needed) at a fixed version, into data/raw/<name>/.
Tasks, features and splits were fixed before Jev was run on any of these datasets.

Group A, labels not known before Jev 1.13 was released:
  brazil, steam, football, stackoverflow, recalls
Group B, new on Kaggle, but the underlying data may have been public earlier:
  tokyo, pakwheels, smartphone, yrbs, gplay, nhanes, gbroads

Shared rules are those of build.py: identifiers dropped, readable labels, stratified 70/30
split with seed 2026, test sets cut to 2,000 rows. Columns that reveal the target are dropped;
the reason is given next to each dataset. `recalls` is split by date instead.
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build  # noqa: E402
from build import mapped, save  # noqa: E402

JEV_RELEASE = "2026-09-17"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/{}?datasetVersionNumber={}"
SOURCES = {
    "brazil": ("pedrozampier/brazil-elections-2026-clean-tse-data", 15),
    "steam": ("josehzz/steam-games-jan2024-nov2026-with-ai-tags", 1),
    "football": ("nazarini/2026-global-multi-sport-results-odds-and-tv-rights", 1),
    "stackoverflow": ("kaitoland/stack-overflow-2026-developer-trust-in-ai", 2),
    "recalls": ("puneetgani/openfda-drug-and-device-recalls-enforcement-report", 1),
    "tokyo": ("anindyo237/tokyo-apartment-rental-prices-2026", 13),
    "pakwheels": ("danishjmeo/pakistan-used-cars-dataset-prices-and-specs-2026", 1),
    "smartphone": ("ismrahik/smartphone-addiction-in-adolescents-survey-data", 1),
    "yrbs": ("kavyadhyani/teen-mental-health-social-media-cdc-yrbs-2025", 2),
    "gplay": ("fliarbi/google-play-apps-2026", 2),
    "nhanes": ("cavgarcia/new-stroke-prediction-dataset-nhanes-survey-data", 4),
    "gbroads": ("zehrakamaci/great-britain-road-accidents-2021-2025", 2),
}


def raw(name: str, filename: str) -> Path:
    """Path of a raw file; downloads the dataset on first use."""
    folder = build.RAW / name
    if not folder.is_dir():
        slug, version = SOURCES[name]
        with urllib.request.urlopen(KAGGLE.format(slug, version), timeout=600) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        archive.extractall(folder)
    return next(folder.rglob(filename))


def yes_no(series: pd.Series) -> pd.Series:
    return series.astype(float).map({1.0: "yes", 0.0: "no"})


# --------------------------------------------------------------- group A
STATES = dict(AC="Acre", AL="Alagoas", AM="Amazonas", AP="Amapá", BA="Bahia", CE="Ceará", DF="Distrito Federal",
              ES="Espírito Santo", GO="Goiás", MA="Maranhão", MG="Minas Gerais", MS="Mato Grosso do Sul",
              MT="Mato Grosso", PA="Pará", PB="Paraíba", PE="Pernambuco", PI="Piauí", PR="Paraná",
              RJ="Rio de Janeiro", RN="Rio Grande do Norte", RO="Rondônia", RR="Roraima",
              RS="Rio Grande do Sul", SC="Santa Catarina", SE="Sergipe", SP="São Paulo", TO="Tocantins")


def brazil() -> None:
    # Votes and names are not used. The number of earlier candidacies is left out because the source
    # counts the 2026 candidacy for some candidates and not for others.
    df = pd.read_csv(raw("brazil", "candidaturas_limpas.csv"), low_memory=False)
    for name in ("candidaturas_complementares", "bens_candidatos", "historico_candidaturas"):
        df = df.merge(pd.read_csv(raw("brazil", f"{name}.csv")), on="id_candidato", how="left",
                      validate="one_to_one")
    votes = pd.read_csv(raw("brazil", "votos_candidatos_primeiro_turno.csv"), low_memory=False)
    votes = votes[votes.cargo == "Deputado Federal"]  # presidential candidates have one row per state
    df = df[df.cargo == "DEPUTADO FEDERAL"].merge(
        votes[["id_candidato", "resultado", "destino_votos"]], on="id_candidato", validate="one_to_one")
    df = df[(df.destino_votos == "Válido") & df.resultado.notna()]
    nothing = df.declarou_bens == "N"
    out = pd.DataFrame({
        "state": mapped(df.uf, STATES), "party": df.partido,
        "gender": mapped(df.genero, {"MASCULINO": "male", "FEMININO": "female"}),
        "race": mapped(df.raca_cor, {"BRANCA": "white", "PARDA": "brown (parda)", "PRETA": "black",
                                     "INDÍGENA": "indigenous", "AMARELA": "Asian"}),
        "education": mapped(df.escolaridade, {
            "SUPERIOR COMPLETO": "completed higher education", "SUPERIOR INCOMPLETO": "incomplete higher education",
            "ENSINO MÉDIO COMPLETO": "completed secondary school",
            "ENSINO MÉDIO INCOMPLETO": "incomplete secondary school",
            "ENSINO FUNDAMENTAL COMPLETO": "completed primary school",
            "ENSINO FUNDAMENTAL INCOMPLETO": "incomplete primary school", "LÊ E ESCREVE": "can read and write"}),
        "occupation": df.ocupacao.str.lower().replace("outros", "other"), "age": df.idade_na_posse,
        "n_assets": df.quantidade_bens.mask(nothing, 0), "assets_brl": df.valor_bens_brl.mask(nothing, 0),
        "first_election": df.primeira_eleicao, "elected": df.resultado.str.startswith("Eleito").astype(int)})
    labels = {"state": "state", "party": "party", "gender": "gender", "race": "self-declared race",
              "education": "education", "occupation": "declared occupation (in Portuguese)", "age": "age in years",
              "n_assets": "number of declared assets", "assets_brl": "total value of declared assets in BRL",
              "first_election": "year of the first candidacy on record"}
    save("brazil", out, "elected", [0, 1], ["was not elected", "was elected"],
         "Was this candidate elected to the Chamber of Deputies?",
         "A candidate for federal deputy in the October 2026 general election in Brazil.",
         ["state", "party", "gender", "race", "education", "occupation"], labels,
         notes="First round, 4 October 2026. Only candidates with valid votes.")


def steam() -> None:
    # Review scores are outcomes. Game titles are left out. Tags are in the source's order.
    df = pd.read_csv(raw("steam", "*.csv"), low_memory=False)
    df = df[(df.release_date > JEV_RELEASE) & (df.release_date <= "2026-10-15")].reset_index(drop=True)
    tags = df.tags.fillna("").str.rstrip(".").str.split("|")
    common = tags.explode().value_counts().drop("", errors="ignore").head(40).index
    out = pd.DataFrame({"price": df.base_price_usd, "ai_disclosed": yes_no(df.has_ai_disclosure),
                        "mature": yes_no(df.mature_content)})
    for tag in common:
        out[f"tag: {tag}"] = [int(tag in t) for t in tags]
    out["text"] = [
        f"A game was released on Steam in autumn 2026. The price is {price:g} USD. The store tags are "
        f"{', '.join(t) if t != [''] else 'not given'}. The developer discloses use of generative AI: {ai}. "
        f"Mature content: {mature}."
        for price, t, ai, mature in zip(out.price, tags, out.ai_disclosed, out.mature)]
    out["popular"] = (df.review_count >= 10).astype(int)
    labels = {c: c for c in out.columns.drop(["text", "popular"])}
    save("steam", out, "popular", [0, 1], ["fewer than 10 user reviews", "at least 10 user reviews"],
         "How many user reviews did this game receive within about a month of its release?", "",
         ["ai_disclosed", "mature"], labels, text_column="text",
         notes="Released 18 September to 15 October 2026, reviews counted on 7-8 November 2026. "
               "Tabular models get the 40 most frequent tags as 0/1 columns, the TDM gets the tag list.")


def football() -> None:
    # Scores are outcomes; implied probabilities repeat the odds.
    df = pd.read_csv(raw("football", "*.csv"), low_memory=False)
    df = df[(df.sport == "soccer") & (df.kickoff_utc > "2026-09-18") & df.outcome.isin(["H", "D", "A"])]
    df = df.dropna(subset=["odds_home", "odds_draw", "odds_away"])
    df = df.drop_duplicates(["kickoff_utc", "home_team", "away_team"])
    out = df[["league", "country", "home_team", "away_team", "odds_home", "odds_draw", "odds_away"]].copy()
    out["home_win"] = (df.outcome == "H").astype(int)
    labels = {"league": "competition", "country": "country", "home_team": "home team", "away_team": "away team",
              "odds_home": "decimal betting odds for a home win", "odds_draw": "decimal betting odds for a draw",
              "odds_away": "decimal betting odds for an away win"}
    save("football", out, "home_win", [0, 1], ["draw or away win", "home win"],
         "What was the result of this match?", "A football (soccer) match played in autumn 2026.",
         ["league", "country", "home_team", "away_team"], labels,
         notes="Matches from 18 September to 9 December 2026.")


def stackoverflow() -> None:
    # Other opinions about AI (sentiment, usefulness, satisfaction, complex tasks) are left out:
    # they are close to the target question.
    df = pd.read_csv(raw("stackoverflow", "ai_trust_ml.csv"), low_memory=False)
    codes = pd.read_csv(raw("stackoverflow", "answer_codes.csv"))

    def decode(column: str) -> pd.Series:
        table = codes[codes.code_column == column].set_index("code").label
        return df[column].map(table)

    use = {3: "daily", 2: "weekly", 1: "monthly or less often", 0: "not used"}
    out = pd.DataFrame({
        "age": decode("age_group_code"), "country": df.country, "education": df.education,
        "employment": df.employment, "coder_type": df.coder_type, "role": df.role, "industry": df.industry,
        "org_size": decode("org_size_code"), "years_coding": df.years_coding,
        "job_satisfaction": df.job_satisfaction,
        "assistants": mapped(df.ai_freq_coding_assistants_code, use), "chat": mapped(df.ai_freq_chat_tools_code, use),
        "agents": mapped(df.ai_freq_agents_code, use), "ai_hours": decode("ai_share_of_workday_code"),
        "org_ai_use": df.org_ai_use, "avoid_reason": df.ai_avoid_reason, "trust": df.ai_trust_broad})
    labels = {"age": "age group", "country": "country", "education": "education", "employment": "employment",
              "coder_type": "relation to coding", "role": "role", "industry": "industry",
              "org_size": "organisation size", "years_coding": "years of coding experience",
              "job_satisfaction": "job satisfaction from 0 to 10", "assistants": "use of AI coding assistants",
              "chat": "use of AI chat tools", "agents": "use of AI agents",
              "ai_hours": "time spent working with AI", "org_ai_use": "employer's approach to AI",
              "avoid_reason": "main reason for avoiding AI"}
    save("stackoverflow", out, "trust", [0, 1],
         ["trusts AI output only for low-risk or easily verified tasks, or not at all",
          "trusts AI output for many tasks"],
         "How much does this developer trust the output of AI tools at work?",
         "A respondent of the Stack Overflow Developer Survey 2026.",
         [c for c in labels if c not in ("years_coding", "job_satisfaction")], labels,
         notes="Responses were published on 13 October 2026.")


def recalls() -> None:
    # One recall event often has dozens of nearly identical product rows, so one row per event is kept.
    # Test: classified after the Jev release. Train: classified earlier in 2026.
    df = pd.read_csv(raw("recalls", "*.csv"), low_memory=False)
    df = df[df.classification.isin(["Class I", "Class II", "Class III"])]
    df = df.dropna(subset=["center_classification_date", "reason_for_recall"])
    df = df[df.center_classification_date >= "2026-01-01"].sort_values(["center_classification_date", "recall_number"])
    df = df.drop_duplicates("event_id")

    def short(text: pd.Series) -> pd.Series:
        return text.str.replace(r"\s+", " ", regex=True).str.strip().str.slice(0, 400)

    out = pd.DataFrame({
        "product_type": df.product_type.str.lower(), "country": df.country, "firm": df.recalling_firm,
        "notification": df.initial_firm_notification, "product": short(df.product_description),
        "reason": short(df.reason_for_recall), "class_one": (df.classification == "Class I").astype(int)})
    labels = {"product_type": "product type", "country": "country of the recalling firm", "firm": "recalling firm",
              "notification": "first notification of customers", "product": "product description",
              "reason": "reason for the recall"}
    late = (df.center_classification_date > JEV_RELEASE).to_numpy()
    save("recalls", out[~late], "class_one", [0, 1],
         ["Class II or III (serious harm is unlikely)",
          "Class I (reasonable probability of serious harm or death)"],
         "How did the FDA classify this recall?", "A recall of a drug or medical device in the United States in 2026.",
         list(labels), labels, test=out[late],
         notes=f"One row per recall event. Split by classification date: train 1 January to {JEV_RELEASE}, "
               "test later. Texts cut to 400 characters.")


# --------------------------------------------------------------- group B
def above_median(values: pd.Series) -> tuple[pd.Series, float]:
    threshold = float(values.median())
    return (values > threshold).astype(int), threshold


def tokyo() -> None:
    # Deposit and key money are multiples of the rent.
    df = pd.read_csv(raw("tokyo", "*.csv"))
    columns = {"Layout": "layout", "Property_Type": "property type", "Ward": "ward or city",
               "Walk_to_Station_mins": "walking time to the nearest station in minutes",
               "Distance_to_Airport_km": "distance to Haneda Airport in km", "Size_sqm": "size in square metres",
               "Floor": "floor", "Total_Floors": "number of floors in the building"}
    df = df.drop_duplicates([*columns, "Monthly_Rent_JPY"])
    out = df[list(columns)].copy()
    out["high_rent"], t = above_median(df.Monthly_Rent_JPY)
    save("tokyo", out, "high_rent", [0, 1], [f"at most {t:,.0f} yen per month", f"more than {t:,.0f} yen per month"],
         "What is the monthly rent of this home?", "A home for rent in the Tokyo area in 2026.",
         ["Layout", "Property_Type", "Ward"], columns, notes="Binary target: rent above the dataset median.")


def pakwheels() -> None:
    # The title and variant repeat the model and year. Values flagged as implausible become missing.
    df = pd.read_csv(raw("pakwheels", "*.csv"))
    df["mileage_km"] = df.mileage_km.mask(df.mileage_flag.notna())
    df["engine_cc"] = df.engine_cc.mask(df.engine_cc_flag.notna())
    columns = {"brand": "brand", "model": "model", "year": "model year", "mileage_km": "mileage in km",
               "fuel_type": "fuel", "transmission": "transmission", "engine_cc": "engine size in cc", "city": "city"}
    df = df.drop_duplicates([*columns, "price_pkr"])
    out = df[list(columns)].copy()
    out["expensive"], t = above_median(df.price_pkr)
    save("pakwheels", out, "expensive", [0, 1],
         [f"at most {t:,.0f} Pakistani rupees", f"more than {t:,.0f} Pakistani rupees"],
         "What is the asking price of this car?", "A used car offered for sale in Pakistan in September 2026.",
         ["brand", "model", "fuel_type", "transmission", "city"], columns,
         notes="Binary target: price above the dataset median.")


def smartphone() -> None:
    # Target: mean of items q10-q20. Items on consequences of use (q21-q35) are left out: they
    # measure nearly the same thing as the addiction scale.
    df = pd.read_csv(raw("smartphone", "smartphone_addiction_survey.csv"))
    agree = {1: "strongly disagree", 2: "disagree", 3: "neutral", 4: "agree", 5: "strongly agree"}
    items = {"q01": "answer to 'I use my phone to communicate with friends or family'", "q02": "answer to 'I use my phone for social networking'",
             "q04": "answer to 'I use my phone for online learning'", "q06": "answer to 'I use my phone for gaming'",
             "q07": "answer to 'I use my phone to relieve stress'", "q08": "answer to 'I use my phone when I feel bored'",
             "q36": "answer to 'My parents monitor my phone use'", "q37": "answer to 'My parents limit my screen time'",
             "q40": "answer to 'Online learning increased my phone use'", "q42": "answer to 'I use my phone more when I feel lonely'"}
    out = df[["age", "gender", "residence", "first_phone_age", "avg_daily_use_code", "wakeup_use_code"]].copy()
    out["after_bedtime"] = mapped(df.after_bedtime_use_code, {1: "never", 2: "1-2 nights per week",
                                                              3: "3-4 nights per week", 4: "every night"})
    for item in items:
        out[item] = mapped(df[item], agree)
    out["high_score"], t = above_median(df.score_sas)
    labels = {"age": "age in years", "gender": "gender", "residence": "area of residence",
              "first_phone_age": "age at the first own phone",
              "avg_daily_use_code": "daily phone use on a scale from 1 (least) to 5 (most)",
              "wakeup_use_code": "phone use after waking on a scale from 1 (latest) to 5 (immediately)",
              "after_bedtime": "phone use after bedtime", **items}
    save("smartphone", out, "high_score", [0, 1], ["at or below the median", "above the median"],
         "Is this pupil's smartphone addiction score above the median of the surveyed pupils?",
         "A secondary school pupil answered a survey on smartphone use.",
         ["gender", "residence", "after_bedtime", *items], labels,
         notes=f"Target: mean of 11 addiction items (1-6) above the median ({t:.2f}).")


def yrbs() -> None:
    # Questions on suicide, self-harm and mental health are left out: they are close to the target.
    df = pd.read_csv(raw("yrbs", "yrbs_2025.csv"), low_memory=False).dropna(subset=["sad_or_hopeless"])

    def first_number(column: str) -> pd.Series:
        return df[column].str.extract(r"(\d+)")[0].astype(float)

    out = pd.DataFrame({
        "age": first_number("age"), "sex": df.sex, "grade": df.grade,
        "social_media": df.social_media_use, "sleep": first_number("sleep_hours_school_night"),
        "active_days": first_number("active_60min_days_7d"), "teams": first_number("sports_teams_12mo"),
        "breakfast_days": first_number("breakfast_days_7d"), "bullied_school": df.bullied_at_school,
        "bullied_online": df.bullied_electronically, "vaped": df.ever_vaped, "alcohol": df.alcohol_days_30d,
        "close_to_school": df.feel_close_to_school, "insulted_home": df.insulted_at_home,
        "food_worry": df.food_worry, "sad": df.sad_or_hopeless})
    labels = {"age": "age in years", "sex": "sex", "grade": "school grade", "social_media": "social media use",
              "sleep": "number of hours of sleep on a school night", "active_days": "number of days per week with 60 minutes of activity",
              "teams": "number of sports teams in the past year", "breakfast_days": "number of days per week with breakfast",
              "bullied_school": "experience of being bullied at school in the past year", "bullied_online": "experience of being bullied online in the past year",
              "vaped": "answer to 'Have you ever used a vape?'", "alcohol": "number of days with alcohol in the past 30 days",
              "close_to_school": "answer to 'I feel close to people at my school'",
              "insulted_home": "frequency of being insulted or put down by an adult at home",
              "food_worry": "frequency of worrying about running out of food at home"}
    numeric = ["age", "sleep", "active_days", "teams", "breakfast_days"]
    save("yrbs", out, "sad", ["No", "Yes"], ["no", "yes"],
         "Did this student feel so sad or hopeless almost every day for two weeks or more in a row that they "
         "stopped doing some usual activities?",
         "A US high school student answered the 2025 Youth Risk Behavior Survey.",
         [c for c in labels if c not in numeric], labels)


def gplay() -> None:
    # Ratings and reviews are outcomes. Days on the market are known at collection time.
    df = pd.read_csv(raw("gplay", "*.csv"), low_memory=False)
    df = df[df.released.fillna("").str.startswith("2026")]
    installs = df.installs.str.replace(r"[+,]", "", regex=True).astype(float)
    released = pd.to_datetime(df.released)
    out = pd.DataFrame({
        "genre": df.genre, "is_game": yes_no(df.is_game), "price": df.price, "ads": yes_no(df.contains_ads),
        "iap": yes_no(df.offers_iap), "content_rating": df.content_rating,
        "days": (released.max() - released).dt.days, "popular": (installs >= 10_000).astype(int)})
    labels = {"genre": "genre", "is_game": "answer to whether it is a game", "price": "price in USD", "ads": "presence of ads",
              "iap": "presence of in-app purchases", "content_rating": "content rating", "days": "number of days since release"}
    save("gplay", out, "popular", [0, 1], ["fewer than 10,000 installs", "at least 10,000 installs"],
         "How many installs does this app have?",
         "An Android app released on Google Play in 2026 that already has at least 1,000 installs.",
         ["genre", "is_game", "ads", "iap", "content_rating"], labels)


def nhanes() -> None:
    # Borderline diabetes is excluded. Heart attack and heart failure have identical counts in the
    # source, which suggests a copying error, so neither is used. BMI category repeats BMI.
    df = pd.read_csv(raw("nhanes", "*.csv"))
    df = df[df.diabetes.isin([0, 1])]
    conditions = {"hypertension": "high blood pressure", "high_cholesterol": "high cholesterol",
                  "coronary_heart_disease": "coronary heart disease", "angina": "angina", "stroke": "stroke",
                  "cancer": "cancer", "thyroid_problem": "thyroid problem", "liver_condition": "liver condition",
                  "kidney_disease": "kidney disease"}
    labels = {"gender": "gender", "age": "age in years", "race": "race or ethnicity", "weight_kg": "weight in kg",
              "height_cm": "height in cm", "bmi": "body mass index", "education": "education",
              "marital_status": "marital status", "employment_status": "employment",
              "sleep_duration_hours": "number of hours of sleep", "smoking_status": "smoking",
              "alcohol_frequency": "alcohol use", **{c: f"history of {t}" for c, t in conditions.items()}}
    out = df[list(labels)].copy()
    for column in conditions:
        out[column] = yes_no(out[column])
    out["diabetes"] = df.diabetes.astype(int)
    numeric = ["age", "weight_kg", "height_cm", "bmi", "sleep_duration_hours"]
    save("nhanes", out, "diabetes", [0, 1], ["no diabetes", "diabetes"],
         "Has a doctor ever told this person that they have diabetes?",
         "An adult participant of a US national health survey (NHANES).",
         [c for c in labels if c not in numeric], labels)


def gbroads() -> None:
    # Casualty counts by severity are the target itself.
    df = pd.read_csv(raw("gbroads", "*.csv"), low_memory=False)
    df = df[df.year == 2025].reset_index(drop=True)
    labels = {"month": "month", "weekday": "day of the week", "hour": "hour of the day",
              "speed_limit": "speed limit in mph", "road_type": "road type", "junction_detail": "junction",
              "junction_control": "junction control", "weather_conditions": "weather", "light_conditions": "light",
              "road_surface_conditions": "road surface", "urban_or_rural_area": "area",
              "number_of_vehicles": "number of vehicles", "vehicles_car": "number of cars",
              "vehicles_motorcycle": "number of motorcycles", "vehicles_pedal_cycle": "number of bicycles",
              "vehicles_van_lgv": "number of vans", "vehicles_hgv": "number of heavy goods vehicles",
              "vehicles_bus_coach": "number of buses", "number_of_casualties": "number of people injured",
              "casualties_pedestrian": "number of pedestrians injured"}
    out = df[list(labels)].replace({"unknown (self reported)": np.nan, "Unknown": np.nan, "Unallocated": np.nan})
    out["month"] = pd.to_datetime(df.date).dt.month_name()
    out["severe"] = df.collision_severity.isin(["Serious", "Fatal"]).astype(int)
    categorical = ["month", "weekday", "road_type", "junction_detail", "junction_control", "weather_conditions",
                   "light_conditions", "road_surface_conditions", "urban_or_rural_area"]
    save("gbroads", out, "severe", [0, 1], ["slight injuries only", "at least one serious or fatal injury"],
         "How severe was this road accident?", "A road accident with injuries in Great Britain in 2025.",
         categorical, labels)


BUILDERS = {f.__name__: f for f in (brazil, steam, football, stackoverflow, recalls, tokyo, pakwheels, smartphone,
                                     yrbs, gplay, nhanes, gbroads)}

if __name__ == "__main__":
    for dataset in sys.argv[1:] or list(BUILDERS):
        BUILDERS[dataset]()
