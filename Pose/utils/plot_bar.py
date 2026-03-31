import matplotlib.pyplot as plt
import numpy as np

y = [783, 581, 277, 146, 72, 45, 45, 22, 26, 20]
# [0, 665, 1568, 1779, 1845, 1865, 1881, 1885, 1887, 1887, 1887]

# 仿真数据集 -初始平移误差 [514, 551, 269, 160, 109, 62, 42, 47, 34, 19]
#          -细化平移误差 [783, 581, 277, 146, 72, 45, 45, 22, 26, 20]
#          -初始旋转误差
#          -细化旋转误差

# 真实数据集 -初始平移误差 [26, 146, 271, 324, 279, 224, 184, 165, 105, 73]
#          -细化平移误差 [783, 581, 277, 146, 72, 45, 42, 45, 22, 26, 20]


bar_width = 1

plt.bar(range(len(y)), y, width=bar_width, align='edge', color='skyblue', edgecolor='black')

plt.xlabel('Translation error(m)', fontsize=18)
plt.ylabel('count', fontsize=18)

plt.xticks(range(len(y) + 1), ['%.2f' % (i * 0.01) for i in range(len(y) + 1)])
# plt.xticks(range(len(y) + 1), range(len(y) + 1))

# plt.legend()
# plt.ylim(0, 180)
plt.xlim(0, 10)

plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(0, color='black', linewidth=0.5)

# Refined Initial
plt.savefig('Refined-Translation-error.png')

plt.show()
