import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 读取 CSV 文件
df = pd.read_csv('displacement.csv')  # 替换为你的文件名或路径

# 获取最大 row 和 col，用于构建网格大小
max_row = df['row'].max() + 1
max_col = df['col'].max() + 1

# 构建网格（初始化）
u_grid = np.full((max_row, max_col), np.nan)
v_grid = np.full((max_row, max_col), np.nan)

# 把 u 和 v 值填入网格对应位置
for _, row in df.iterrows():
    r = int(row['row'])
    c = int(row['col'])
    u_grid[r, c] = row['u']
    v_grid[r, c] = row['v']

# 🔥 画 u 热图
plt.figure(figsize=(10, 4))
plt.imshow(u_grid, cmap='coolwarm', origin='upper')
plt.colorbar(label='u displacement')
plt.title('Heatmap of u displacement')
plt.xlabel('col')
plt.ylabel('row')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.imshow(v_grid, cmap='coolwarm', origin='upper')
plt.colorbar(label='v displacement')
plt.title('Heatmap of v displacement')
plt.xlabel('col')
plt.ylabel('row')
plt.tight_layout()
plt.show()
