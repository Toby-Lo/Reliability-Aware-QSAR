import pandas as pd
from pathlib import Path

#  configure paths 
input_file = Path("./ranked_results.parquet")
output_dir = input_file.parent
output_csv = output_dir / "top1000_full_info.csv"
output_parquet = output_dir / "top1000_full_info.parquet"

if not input_file.exists():
    print(f" file not found : {input_file.resolve()}")
else:
    # 1.  read the complete dataset 
    print(f" reading original  Parquet...")
    df = pd.read_parquet(input_file)
    
    # 2.  extract the first  1000  rows 
    top_1000 = df.head(1000).copy()
    
    # 3.  export  CSV ( for convenient  Excel  inspect )  and  Parquet ( for subsequent scripts )
    top_1000.to_csv(output_csv, index=False)
    top_1000.to_parquet(output_parquet, index=False)
    
    print("-" * 30)
    print(f" export succeeded ！")
    print(f" total rows : {len(top_1000)}")
    print(f" total columns : {top_1000.shape[1]}")
    print(f"CSV  file : {output_csv.name}")
    print(f"Parquet  file : {output_parquet.name}")