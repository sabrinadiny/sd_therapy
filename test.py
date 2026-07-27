#%%
import pandas as pd
from almkanal.almkanal import AlmKanal
import mne

#%%

#subject_id = 'krbe29'
data_path = '/home/sdiny/MasterThesis/data_synced/sinuhe/250116/'

full_path = data_path + '19910703eigl_condition1_safeplace.fif'

raw = mne.io.read_raw(full_path, preload=True)

ak = AlmKanal(raw=raw)


# %%
