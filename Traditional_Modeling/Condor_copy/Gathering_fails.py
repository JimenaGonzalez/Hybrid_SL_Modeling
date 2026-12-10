import pandas as pd
import os

data = pd.read_csv('input_job_complete.txt')
path_files = '/ospool/ap41/data/jimenago14/Traditional_modeling/output_'
new_data = pd.DataFrame()
list_coadds = []

for coadd_id in data['COADD_OBJECT_ID']:
    filepath = f'{path_files}{coadd_id}.tar.gz'
    if (not os.path.exists(filepath)) or (os.path.getsize(filepath) == 0):
        list_coadds.append(coadd_id)

new_data['COADD_OBJECT_ID'] = list_coadds
new_data.to_csv('coadd_fails.txt', index=False, header=False)

print(f'{len(list_coadds)} of {len(data)} outputs missing or empty')