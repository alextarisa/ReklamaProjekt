
import pandas as pd
import re


def strip_emoji(text):
    RE_EMOJI = re.compile(u'([\U00002600-\U000027BF])|([\U0001f300-\U0001f64F])|([\U0001f680-\U0001f6FF])')
    return RE_EMOJI.sub(r'', text)



excel_file = 'ReklamaExel.xlsx'
ig_data = pd.read_excel(excel_file)

df = pd.DataFrame(ig_data)
df['Opis_czysty'] = df['Opis_czysty'].apply(lambda x: strip_emoji(x))


df.to_csv('ReklamaClean.csv', sep='\t', encoding='utf-8', index=False, header=True)


