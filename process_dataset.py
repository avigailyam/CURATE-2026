# Adapted from TabSyn's process_dataset.py (https://github.com/amazon-science/tabsyn). TabSyn's license: Apache-2.0.
import numpy as np
import pandas as pd
import os
import sys
import json
import argparse

TYPE_TRANSFORM ={
    'float', np.float32,
    'str', str,
    'int', int
}

INFO_PATH = 'datasets'

parser = argparse.ArgumentParser(description='process dataset')

# General configs
parser.add_argument('--dataname', type=str, default=None, help='Name of dataset.')
args = parser.parse_args()


def get_column_name_mapping(data_df, num_col_idx, cat_col_idx, target_col_idx, column_names = None):
    
    if not column_names:
        column_names = np.array(data_df.columns.tolist())
    

    idx_mapping = {}

    curr_num_idx = 0
    curr_cat_idx = len(num_col_idx)
    curr_target_idx = curr_cat_idx + len(cat_col_idx)

    for idx in range(len(column_names)):

        if idx in num_col_idx:
            idx_mapping[int(idx)] = curr_num_idx
            curr_num_idx += 1
        elif idx in cat_col_idx:
            idx_mapping[int(idx)] = curr_cat_idx
            curr_cat_idx += 1
        else:
            idx_mapping[int(idx)] = curr_target_idx
            curr_target_idx += 1


    inverse_idx_mapping = {}
    for k, v in idx_mapping.items():
        inverse_idx_mapping[int(v)] = k
        
    idx_name_mapping = {}
    
    for i in range(len(column_names)):
        idx_name_mapping[int(i)] = column_names[i]

    return idx_mapping, inverse_idx_mapping, idx_name_mapping


def preprocess_compas():
    import os
    import re
    import json
    import numpy as np
    import pandas as pd

    with open(f"{INFO_PATH}/compas/info.json", "r") as f:
        info = json.load(f)

    raw_path = info["raw_data_path"]
    save_path = info["data_path"]

    data_df = pd.read_csv(raw_path)

    c_in = pd.to_datetime(data_df["c_jail_in"], errors="coerce")
    c_out = pd.to_datetime(data_df["c_jail_out"], errors="coerce")
    data_df["jail_days"] = (c_out.dt.normalize() - c_in.dt.normalize()).dt.days
    data_df = data_df[data_df["jail_days"].notna()]
    data_df = data_df[data_df["jail_days"] >= 0]



    def normalize_charge_desc(desc):
        if pd.isna(desc):
            return np.nan

        s = str(desc).strip().lower()
        if not s:
            return np.nan

        s = s.replace("/", " ")
        s = s.replace("-", " ")
        s = s.replace("_", " ")
        s = s.replace(",", " ")
        s = re.sub(r"[^a-z0-9\s]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()

        replacements = {
            "w o": "without",
            "w ": "with ",
            "wo ": "without ",
            "lic ": "license ",
            " dl ": " driver license ",
            " drivg ": " driving ",
            " suspd ": " suspended ",
            " revk ": " revoked ",
            " veh ": " vehicle ",
            " prop ": " property ",
            " struct ": " structure ",
            " conv ": " conveyance ",
            " occp ": " occupied ",
            " unocc ": " unoccupied ",
            " att ": " attempt ",
            " leo ": " law enforcement officer ",
            " dom ": " domestic ",
            " viol ": " violence ",
            " injunct ": " injunction ",
            " cntrft ": " counterfeit ",
            " contrft ": " counterfeit ",
            " subst ": " substance ",
            " contr sub ": " controlled substance ",
            " w int ": " with intent ",
            " i d s ": " intent deliver sell ",
            " sel del ": " sell deliver ",
            " pur ": " purchase ",
            " del ": " deliver ",
            " tresspass ": " trespass ",
            " dwls ": " driving while license suspended ",
            " dui ": " driving under influence ",
            " dwi ": " driving under influence ",
            " lasc ": " lascivious ",
            " lewdness ": " lewd ",
            " batt ": " battery ",
            " agg ": " aggravated ",
            " crimin ": " criminal ",
            " crim ": " criminal ",
            " poss ": " possession ",
            " opert ": " operating ",
        }

        s = f" {s} "
        for old, new in replacements.items():
            s = s.replace(old, f" {new} ")
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def map_charge_desc(desc):
        s = normalize_charge_desc(desc)
        if pd.isna(s):
            return np.nan

        if "arrest case no charge" in s:
            return "no_charge"

        if any(k in s for k in [
            "sexual", "sex offender", "lewd", "lascivious",
            "molest", "voyeur", "pornography", "prostitution",
            "prostitute", "assignation"
        ]):
            return "sex_offense"

        if any(k in s for k in [
            "murder", "manslaughter", "kidnapping", "false imprisonment"
        ]):
            return "homicide_kidnapping"

        if any(k in s for k in [
            "robbery", "carjacking", "snatch"
        ]):
            return "robbery_carjacking"

        if any(k in s for k in [
            "burglary", "burgl", "burglary tools", "trespass"
        ]):
            return "burglary_trespass"

        if any(k in s for k in [
            "theft", "stolen property", "shoplifting", "retail theft",
            "dealing in stolen", "failure to return hired vehicle",
            "fail to redeliver", "innkeeper", "food or lodging", "taxi cab charge"
        ]):
            return "theft"

        if any(k in s for k in [
            "firearm", "weapon", "ammo", "ammunition", "concealed",
            "open carrying", "missile", "shoot", "discharge firearm"
        ]):
            return "weapon"

        if any(k in s for k in [
            "cocaine", "cannabis", "heroin", "meth", "mdma", "ecstasy",
            "oxycodone", "alprazolam", "morphine", "hydromorphone",
            "hydrocodone", "lorazepam", "diazepam", "amphetamine",
            "fentanyl", "clonazepam", "codeine", "methadone", "lsd",
            "phentermine", "butylone", "ethylone", "xlr11", "jwh",
            "controlled substance", "drug paraphernalia", "paraphernalia",
            "prescription", "traffick", "with intent", "deliver cocaine",
            "deliver cannabis", "purchase cannabis", "purchase cocaine"
        ]):
            return "drug"

        if any(k in s for k in [
            "driving under influence",
            "driving",
            "driver",
            "blood alcohol",
            "serious bodily injury",
            "property damage injury",
            "property damage personal injury"
        ]):
            return "dui"

        if any(k in s for k in [
            "driver license", "license suspended", "license revoked",
            "operating without valid license", "valid license",
            "vehicle", "scene of accident", "reckless driving",
            "register vehicle", "license restrictions", "license tag",
            "boater safety", "insurance card", "driving while"
        ]):
            return "driving_license"

        if any(k in s for k in [
            "fraud", "forged", "forgery", "uttering", "identity",
            "false name", "counterfeit", "credit card", "defraud",
            "false info", "insurance", "worthless", "imperson",
            "scanning device", "money launder", "bank bills",
            "payment instrument", "invalid insur", "telemarketing",
            "false bomb report", "false 911"
        ]):
            return "fraud_identity_counterfeit"

        if any(k in s for k in [
            "tamper", "evidence", "witness", "victim", "resist", "obstruct",
            "law enforcement officer", "flee", "eluding", "injunction",
            "pretrial release", "restraining order", "escape", "aiding escape",
            "dna sample", "career offender", "harass witness"
        ]):
            return "obstruction_court_violation"

        if any(k in s for k in [
            "battery", "assault", "abuse", "neglect child", "child abuse",
            "domestic violence", "stalking", "culpable negligence",
            "harm public servant", "threat public servant", "elderly person"
        ]):
            return "violent"

        if any(k in s for k in [
            "criminal mischief", "arson", "disorderly", "intoxication",
            "loitering", "prowling", "littering", "public danger",
            "consume alcoholic", "gambling", "school grounds",
            "disturb education", "baiting animals", "cruelty to animals",
            "obstruct fire equipment", "911 system", "panhandle", "beg"
        ]):
            return "property_public_order"

        if any(k in s for k in [
            "principal in the first degree",
            "criminal attempt", "attempt ",
            "solicitation", "solicit ",
            "conspiracy", "consp ",
            "aide abet"
        ]):
            return "attempt_conspiracy_accessory"

        return "other"

    data_df["c_charge_desc_normalized"] = data_df["c_charge_desc"].apply(normalize_charge_desc)
    data_df["c_charge_category"] = data_df["c_charge_desc"].apply(map_charge_desc)

    cols = [
        "age",
        "sex",
        "race",
        "priors_count",
        "c_charge_degree",
        "c_charge_category",
        "decile_score",
        "jail_days",
        "two_year_recid",
    ]
    df = data_df[cols].copy()

    numeric_cols = [
    "age",
    "priors_count",
    "decile_score",
    "jail_days",
    ]

    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["sex"] = df["sex"].astype(str).str.strip()
    df["race"] = df["race"].astype(str).str.strip()
    df["c_charge_degree"] = df["c_charge_degree"].astype(str).str.strip().str.upper()
    df["c_charge_category"] = df["c_charge_category"].astype(str).str.strip()

    df = df[df["c_charge_degree"].isin(["F", "M"])]

    df["two_year_recid"] = pd.to_numeric(df["two_year_recid"], errors="coerce")
    df = df.dropna(subset=["two_year_recid"])
    df["two_year_recid"] = df["two_year_recid"].astype(int).astype(str)

    df["priors_count"] = df["priors_count"].fillna(0)

    df = df.dropna(subset=[
        "age",
        "sex",
        "race",
        "priors_count",
        "c_charge_category",
        "decile_score",
        "jail_days",
    ])
    invalid_cat_values = {"", "nan", "none"}
    df = df[
        ~df["sex"].str.lower().isin(invalid_cat_values) &
        ~df["race"].str.lower().isin(invalid_cat_values) &
        ~df["c_charge_category"].str.lower().isin(invalid_cat_values)
    ]

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)

    total_rows = len(df)
    other_count = (df["c_charge_category"] == "other").sum()
    other_pct = (other_count / total_rows * 100) if total_rows > 0 else 0.0

    print("COMPAS preprocessing completed.")
    print("Rows:", total_rows)
    print("Columns:", df.shape[1])
    print()
    print("c_charge_category value counts:")
    print(df["c_charge_category"].value_counts(dropna=False))
    print()
    print("c_charge_category == 'other':", other_count)
    print("c_charge_category total rows:", total_rows)
    print("c_charge_category other percentage: {:.2f}%".format(other_pct))
    print()

    other_mask = data_df["c_charge_category"] == "other"

    print("Top ORIGINAL c_charge_desc values that mapped to OTHER:")
    print(
        data_df.loc[other_mask, "c_charge_desc"]
        .astype(str)
        .str.strip()
        .value_counts()
        .head(100)
    )
    print()

    print("Top NORMALIZED c_charge_desc values that mapped to OTHER:")
    print(
        data_df.loc[other_mask, "c_charge_desc_normalized"]
        .dropna()
        .value_counts()
        .head(100)
    )
    

def train_val_test_split(data_df, cat_columns, num_train = 0, num_test = 0):
    total_num = data_df.shape[0]
    idx = np.arange(total_num)


    seed = 1234

    while True:
        np.random.seed(seed)
        np.random.shuffle(idx)

        train_idx = idx[:num_train]
        test_idx = idx[-num_test:]


        train_df = data_df.loc[train_idx]
        test_df = data_df.loc[test_idx]



        flag = 0
        for i in cat_columns:
            if len(set(train_df[i])) != len(set(data_df[i])):
                flag = 1
                break

        if flag == 0:
            break
        else:
            seed += 1
        
    return train_df, test_df, seed    


def process_data(name):

    if name == 'compas':
        preprocess_compas()

    with open(f'{INFO_PATH}/{name}/info.json', 'r') as f:
        info = json.load(f)

    data_path = info['data_path']
    if info['file_type'] == 'csv':
        data_df = pd.read_csv(data_path, header = info['header'])

    elif info['file_type'] == 'xls':
        data_df = pd.read_excel(data_path, sheet_name='Data', header=1)
        data_df = data_df.drop('ID', axis=1)

    num_data = data_df.shape[0]

    column_names = info['column_names'] if info['column_names'] else data_df.columns.tolist()
 
    num_col_idx = info['num_col_idx']
    cat_col_idx = info['cat_col_idx']
    target_col_idx = info['target_col_idx']

    idx_mapping, inverse_idx_mapping, idx_name_mapping = get_column_name_mapping(data_df, num_col_idx, cat_col_idx, target_col_idx, column_names)

    num_columns = [column_names[i] for i in num_col_idx]
    cat_columns = [column_names[i] for i in cat_col_idx]
    target_columns = [column_names[i] for i in target_col_idx]

    if info['test_path']:

        # if testing data is given
        test_path = info['test_path']

        with open(test_path, 'r') as f:
            lines = f.readlines()[1:]
            test_save_path = f'datasets/{name}/test.data'
            if not os.path.exists(test_save_path):
                with open(test_save_path, 'a') as f1:     
                    for line in lines:
                        save_line = line.strip('\n').strip('.')
                        f1.write(f'{save_line}\n')

        test_df = pd.read_csv(test_save_path, header = None)
        train_df = data_df

    else:  
        # Train/ Test Split, 90% Training, 10% Testing (Validation set will be selected from Training set)

        num_train = int(num_data*0.9)
        num_test = num_data - num_train

        train_df, test_df, seed = train_val_test_split(data_df, cat_columns, num_train, num_test)
    

    train_df.columns = range(len(train_df.columns))
    test_df.columns = range(len(test_df.columns))

    print(name, train_df.shape, test_df.shape, data_df.shape)

    col_info = {}
    
    for col_idx in num_col_idx:
        col_info[col_idx] = {}
        col_info['type'] = 'numerical'
        col_info['max'] = float(train_df[col_idx].max())
        col_info['min'] = float(train_df[col_idx].min())
     
    for col_idx in cat_col_idx:
        col_info[col_idx] = {}
        col_info['type'] = 'categorical'
        col_info['categorizes'] = list(set(train_df[col_idx]))    

    for col_idx in target_col_idx:
        if info['task_type'] == 'regression':
            col_info[col_idx] = {}
            col_info['type'] = 'numerical'
            col_info['max'] = float(train_df[col_idx].max())
            col_info['min'] = float(train_df[col_idx].min())
        else:
            col_info[col_idx] = {}
            col_info['type'] = 'categorical'
            col_info['categorizes'] = list(set(train_df[col_idx]))      

    info['column_info'] = col_info

    train_df.rename(columns = idx_name_mapping, inplace=True)
    test_df.rename(columns = idx_name_mapping, inplace=True)

    if name == 'adult' and 'workclass' in train_df.columns and 'occupation' in train_df.columns:
        # Occupation '?' of respondents who never worked becomes the category 'Not-working'.
        mask_train = (train_df['workclass'].str.strip() == 'Never-worked') & (train_df['occupation'].str.strip() == '?')
        mask_test = (test_df['workclass'].str.strip() == 'Never-worked') & (test_df['occupation'].str.strip() == '?')
        train_df.loc[mask_train, 'occupation'] = ' Not-working'
        test_df.loc[mask_test, 'occupation'] = ' Not-working'

    for col in num_columns:
        train_df.loc[train_df[col] == '?', col] = np.nan
    for col in cat_columns:
        train_df.loc[train_df[col] == '?', col] = 'nan'
    for col in num_columns:
        test_df.loc[test_df[col] == '?', col] = np.nan
    for col in cat_columns:
        test_df.loc[test_df[col] == '?', col] = 'nan'


    
    X_num_train = train_df[num_columns].to_numpy().astype(np.float32)
    X_cat_train = train_df[cat_columns].to_numpy()
    y_train = train_df[target_columns].to_numpy()


    X_num_test = test_df[num_columns].to_numpy().astype(np.float32)
    X_cat_test = test_df[cat_columns].to_numpy()
    y_test = test_df[target_columns].to_numpy()

 
    save_dir = f'datasets/{name}'
    np.save(f'{save_dir}/X_num_train.npy', X_num_train)
    np.save(f'{save_dir}/X_cat_train.npy', X_cat_train)
    np.save(f'{save_dir}/y_train.npy', y_train)

    np.save(f'{save_dir}/X_num_test.npy', X_num_test)
    np.save(f'{save_dir}/X_cat_test.npy', X_cat_test)
    np.save(f'{save_dir}/y_test.npy', y_test)

    train_df[num_columns] = train_df[num_columns].astype(np.float32)
    test_df[num_columns] = test_df[num_columns].astype(np.float32)


    train_df.to_csv(f'{save_dir}/train.csv', index = False)
    test_df.to_csv(f'{save_dir}/test.csv', index = False)

    if not os.path.exists(f'ATE-Guided-Tabsyn/synthetic/{name}'):
        os.makedirs(f'ATE-Guided-Tabsyn/synthetic/{name}')
    
    train_df.to_csv(f'ATE-Guided-Tabsyn/synthetic/{name}/real.csv', index = False)
    test_df.to_csv(f'ATE-Guided-Tabsyn/synthetic/{name}/test.csv', index = False)

    print('Numerical', X_num_train.shape)
    print('Categorical', X_cat_train.shape)

    info['column_names'] = column_names
    info['train_num'] = train_df.shape[0]
    info['test_num'] = test_df.shape[0]

    info['idx_mapping'] = idx_mapping
    info['inverse_idx_mapping'] = inverse_idx_mapping
    info['idx_name_mapping'] = idx_name_mapping 

    metadata = {'columns': {}}
    task_type = info['task_type']
    num_col_idx = info['num_col_idx']
    cat_col_idx = info['cat_col_idx']
    target_col_idx = info['target_col_idx']

    for i in num_col_idx:
        metadata['columns'][i] = {}
        metadata['columns'][i]['sdtype'] = 'numerical'
        metadata['columns'][i]['computer_representation'] = 'Float'

    for i in cat_col_idx:
        metadata['columns'][i] = {}
        metadata['columns'][i]['sdtype'] = 'categorical'


    if task_type == 'regression':
        
        for i in target_col_idx:
            metadata['columns'][i] = {}
            metadata['columns'][i]['sdtype'] = 'numerical'
            metadata['columns'][i]['computer_representation'] = 'Float'

    else:
        for i in target_col_idx:
            metadata['columns'][i] = {}
            metadata['columns'][i]['sdtype'] = 'categorical'

    info['metadata'] = metadata

    with open(f'{save_dir}/info.json', 'w') as file:
        json.dump(info, file, indent=4)

    print(f'Processing and Saving {name} Successfully!')

    print(name)
    print('Total', info['train_num'] + info['test_num'])
    print('Train', info['train_num'])
    print('Test', info['test_num'])
    if info['task_type'] == 'regression':
        num = len(info['num_col_idx'] + info['target_col_idx'])
        cat = len(info['cat_col_idx'])
    else:
        cat = len(info['cat_col_idx'] + info['target_col_idx'])
        num = len(info['num_col_idx'])
    print('Num', num)
    print('Cat', cat)


if __name__ == "__main__":

    if args.dataname:
        process_data(args.dataname)
    else:
        for name in ['adult', 'compas', 'german_credit', 'twins', 'stackoverflow', 'acs']:
            process_data(name)

