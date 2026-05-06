import re

# 본문 첫 등장 순서 기준 매핑: old → new
mapping = {
    14: 1,   # Qi & Majda (초록 첫 인용)
    18: 2,   # Shabana (1.1절)
    8: 3,    # Rasheed (1.1절)
    1: 4,    # Han et al. 2021a (1.1절)
    2: 5,    # Han et al. 2021b (1.1절)
    3: 6,    # Choi et al. (1.1절)
    15: 7,   # Strogatz (1.2절)
    16: 8,   # Shinbrot et al. (1.2절)
    17: 9,   # Levien & Tan (1.2절)
    9: 10,   # Yang et al. DIR (1.2절)
    4: 11,   # Fan et al. (1.3절)
    10: 12,  # Branco/SMOGN (1.3절)
    5: 13,   # Raissi/PINN (1.3절)
    6: 14,   # Tang et al. (1.3절)
    22: 15,  # Karniadakis (1.3절)
    7: 16,   # Lin/Focal (1.3절)
    20: 17,  # Greydanus/HNN (2.2절)
    21: 18,  # Lutter/DeLaN (2.2절)
    19: 19,  # Shadden/FTLE (2.3절)
    11: 20,  # Lundby (미인용, 참고문헌 보존)
    12: 21,  # Ben Taieb (미인용, 참고문헌 보존)
    13: 22,  # Silionis (미인용, 참고문헌 보존)
}

filepath = r"C:\Users\user\.gemini\antigravity\brain\03b61647-a2ce-4f5e-b18c-8d99ba6cd5cd\artifacts\full_paper_draft.md"

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()

# 참고문헌 섹션 분리
marker = "## 참고문헌"
idx = content.index(marker)
body = content[:idx]
ref_part = content[idx + len(marker):]

# 1) 본문 인용 번호 치환
def replace_cite(m):
    inner = m.group(1)
    nums = [int(n.strip()) for n in inner.split(',')]
    new_nums = sorted([mapping.get(n, n) for n in nums])
    return '[' + ', '.join(str(n) for n in new_nums) + ']'

body = re.sub(r'\[(\d+(?:\s*,\s*\d+)*)\]', replace_cite, body)

# 2) 참고문헌 항목 파싱
ref_entries = {}
for line in ref_part.split('\n'):
    line_stripped = line.strip()
    m = re.match(r'^\[(\d+)\]\s*(.*)', line_stripped)
    if m:
        ref_entries[int(m.group(1))] = m.group(2)

# 3) 새 순서로 참고문헌 재조립
new_ref_lines = []
for new_num in sorted(mapping.values()):
    old_num = [k for k, v in mapping.items() if v == new_num][0]
    if old_num in ref_entries:
        new_ref_lines.append(f'[{new_num}] {ref_entries[old_num]}')

new_ref_section = '\n\n'.join(new_ref_lines) + '\n'
result = body + marker + '\n\n' + new_ref_section

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(result)

print("=== 레퍼런스 재번호 완료 ===")
print(f"총 {len(mapping)}개 레퍼런스 재배정")
print()
for old, new in sorted(mapping.items(), key=lambda x: x[1]):
    tag = ""
    if old in ref_entries:
        # 저자 추출 (첫 ~30자)
        snippet = ref_entries[old][:60].rstrip()
        tag = f"  ← {snippet}..."
    print(f"  old [{old:2d}] → new [{new:2d}]{tag}")
