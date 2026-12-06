#!/usr/bin/env python3
import pandas as pd
import glob
import os

files = glob.glob("./All features/*.csv")
dfs = []

for f in files:
	print(f"Reading {f}")
	df = pd.read_csv(f, low_memory=False)
	dfs.append(df)

df = pd.concat(dfs, ignore_index=True)
print("Total rows:", len(df))

keep = [
	"flgs", "flgs_number", "proto", "proto_number",
	"pkts", "bytes", "state", "state_number",
	"dur", "mean", "stddev", "sum", "min", "max",
	"spkts", "dpkts", "sbytes", "dbytes", "rate", "srate", "drate",
	"TnBPSrcIP", "TnBPDstIP", "TnP_PSrcIP", "TnP_PDstIP",
	"TnP_PerProto", "TnP_Per_Dport",
	"AR_P_Proto_P_SrcIP", "AR_P_Proto_P_DstIP",
	"N_IN_Conn_P_DstIP", "N_IN_Conn_P_SrcIP",
	"AR_P_Proto_P_Sport", "AR_P_Proto_P_Dport",
	"Pkts_P_State_P_Protocol_P_DestIP", "Pkts_P_State_P_Protocol_P_SrcIP",
	"attack"
]

df_clean = df[keep].copy()
df_clean = df_clean.dropna()

out_dir = "./clean"
os.makedirs(out_dir, exist_ok=True)

out_file = os.path.join(out_dir, "bot-iot_clean.csv")
df_clean.to_csv(out_file, index=False, header=False)

print(f"Wrote {out_file} with shape {df_clean.shape}")
