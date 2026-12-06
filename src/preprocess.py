import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

ATTACK_MAPPING = {
    "normal": "Normal",
    # DoS / DDoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "mailbomb": "DoS",
    # Probe / Port Scan
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # Brute Force / R2L
    "guess_passwd": "Brute Force",
    "ftp_write": "R2L", "imap": "R2L", "multihop": "R2L", "phf": "R2L",
    "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L", "sendmail": "R2L",
    "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "worm": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "httptunnel": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R"
}

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


def load_and_preprocess(filepath, fit_objects=None):
    df = pd.read_csv(filepath, names=COLUMNS)
    df.drop(columns=["difficulty"], inplace=True, errors="ignore")

    if "label" in df.columns:
        df["label"] = df["label"].astype(str).str.strip().map(
            lambda x: ATTACK_MAPPING.get(x, "Other")
        )
        y = df["label"]
        X = df.drop(columns=["label"])
    else:
        y = None
        X = df.copy()

    num_cols = [c for c in X.columns if c not in CATEGORICAL_COLS]

    if fit_objects is None:
        encoders = {}
        for col in CATEGORICAL_COLS:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le

        imputer = SimpleImputer(strategy="mean")
        X[num_cols] = imputer.fit_transform(X[num_cols])

        scaler = StandardScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y) if y is not None else None

        fit_objects = {
            "encoders": encoders,
            "imputer": imputer,
            "scaler": scaler,
            "label_encoder": label_encoder,
            "feature_columns": list(X.columns),
        }
    else:
        encoders = fit_objects["encoders"]
        for col in CATEGORICAL_COLS:
            le = encoders[col]
            known = set(le.classes_)
            X[col] = X[col].astype(str).map(lambda v: v if v in known else le.classes_[0])
            X[col] = le.transform(X[col])

        X[num_cols] = fit_objects["imputer"].transform(X[num_cols])
        X_scaled = pd.DataFrame(
            fit_objects["scaler"].transform(X), columns=fit_objects["feature_columns"]
        )
        y_encoded = (
            fit_objects["label_encoder"].transform(y)
            if y is not None and set(y).issubset(set(fit_objects["label_encoder"].classes_))
            else None
        )

    return X_scaled, y_encoded, fit_objects