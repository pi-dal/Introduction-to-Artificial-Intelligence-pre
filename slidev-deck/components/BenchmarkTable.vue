<script setup lang="ts">
const rows = [
  {
    id: 'M1',
    name: '实验五 3 层 CNN',
    change: '普通交叉熵 · 不做数据增强',
    dye: '3ch 染色',
    proto: '1×',
    acc: '77.8%',
    bal: '48.6%',
    f1: '51.5%',
    mit: '27.8%',
    mae: '0.23 格',
    auc: '95.2%',
    tone: 'base',
    click: 0,
  },
  {
    id: 'M2',
    name: '残差改进版',
    change: '+ 残差/去大连接 · 环形损失 · 旋转采样',
    dye: '3ch 染色',
    proto: '1×',
    acc: '78.7%',
    bal: '81.7%',
    f1: '76.1%',
    mit: '84.7%',
    mae: '0.22 格',
    auc: '96.7%',
    tone: 'base',
    click: 1,
  },
  {
    id: 'M3',
    name: '轻快注意力版',
    change: '+ 注意力门控（~2,890 张/秒）',
    dye: '3ch 染色',
    proto: '1×',
    acc: '78.1%',
    bal: '83.0%',
    f1: '81.2%',
    mit: '88.1%',
    mae: '0.22 格',
    auc: '96.6%',
    tone: 'base',
    click: 1,
  },
  {
    id: 'M4',
    name: '本地 ResNet-18',
    change: '+ 预训练迁移 · 改小首层（本地参照）',
    dye: '3ch 染色',
    proto: '1×',
    acc: '80.0%',
    bal: '86.5%',
    f1: '85.4%',
    mit: '92.0%',
    mae: '0.20 格',
    auc: '97.2%',
    tone: 'teacher',
    click: 1,
  },
  {
    id: 'M4*',
    name: 'Colab 蒸馏教师',
    change: '同 M4 结构，Colab T4 训出（带教教师）',
    dye: '3ch 染色',
    proto: '1×',
    acc: '81.3%',
    bal: '87.3%',
    f1: '88.0%',
    mit: '92.6%',
    mae: '0.19 格',
    auc: '97.3%',
    tone: 'teacher',
    click: 1,
  },
  {
    id: 'M5',
    name: '旧版不染色对照',
    change: '同 M3 结构，直接关掉核荧光通道',
    dye: '2ch 零染色',
    proto: '1×',
    acc: '76.3%',
    bal: '70.5%',
    f1: '68.8%',
    mit: '67.4%',
    mae: '0.24 格',
    auc: '95.3%',
    tone: 'lf-old',
    click: 2,
  },
  {
    id: 'M6a',
    name: '纯自然光对照',
    change: '改造版 ResNet-18（无蒸馏 · 4 视角）',
    dye: '2ch 零染色',
    proto: '4×',
    acc: '78.0%',
    bal: '78.7%',
    f1: '79.3%',
    mit: '81.2%',
    mae: '0.22 格',
    auc: '96.6%',
    tone: 'lf-mid',
    click: 2,
  },
  {
    id: 'M6',
    name: '蒸馏+虚拟染色',
    change: '+ 跨模态蒸馏 + 虚拟染色 + 4 视角',
    dye: '2ch 零染色',
    proto: '4×',
    acc: '81.4%',
    bal: '78.5%',
    f1: '80.5%',
    mit: '77.0%',
    mae: '0.19 格',
    auc: '97.4%',
    tone: 'hero',
    click: 2,
  },
]
</script>

<template>
  <div>
    <table class="w-full border-collapse text-[11px] tabular-nums border-t-[1.5px] border-b-[1.5px] border-[#26382E] !my-0">
      <thead>
        <tr class="border-b border-[#C8D5CE] text-[#3E4F46] text-[10px]">
          <th class="!py-1 !pr-1.5 !pl-0 text-left font-semibold">模型</th>
          <th class="!py-1 !px-1.5 text-left font-semibold">相对改动</th>
          <th class="!py-1 !px-1.5 text-center font-semibold">输入模式</th>
          <th class="!py-1 !px-1 text-center font-semibold">口径</th>
          <th class="!py-1 !px-1.5 text-right font-semibold">总准确率</th>
          <th class="!py-1 !px-1.5 text-right font-semibold">七期均衡分</th>
          <th class="!py-1 !px-1.5 text-right font-semibold">宏平均 F1</th>
          <th class="!py-1 !px-1.5 text-right font-semibold">分裂期召回</th>
          <th class="!py-1 !px-1.5 text-right font-semibold">平均偏差</th>
          <th class="!py-1 !pl-1.5 !pr-0 text-right font-semibold">综合排序</th>
        </tr>
      </thead>
      <tbody class="divide-y divide-[#E6ECE8]">
        <tr
          v-for="r in rows"
          :key="r.id"
          v-click="r.click > 0 ? r.click : false"
          class="transition-opacity duration-300"
          :class="
            r.tone === 'hero'
              ? 'bg-[#E5F2EA] text-[#14442C] font-semibold'
              : r.tone === 'teacher'
                ? 'bg-[#F0F4F7] text-[#2B465A]'
                : r.tone === 'lf-old'
                  ? 'bg-[#FBF5E8] text-[#7D4B0A]'
                  : r.tone === 'lf-mid'
                    ? 'bg-[#F3F8F5] text-[#23523B]'
                    : 'text-[#24302A]'
          "
        >
          <td class="!py-1 !pr-1.5 !pl-0 whitespace-nowrap">
            <span class="font-mono font-bold mr-1">{{ r.id }}</span>
            <span>{{ r.name }}</span>
          </td>
          <td class="!py-1 !px-1.5 text-[10px] opacity-85">{{ r.change }}</td>
          <td class="!py-1 !px-1.5 text-center text-[10px] whitespace-nowrap">{{ r.dye }}</td>
          <td class="!py-1 !px-1 text-center font-mono text-[10px] whitespace-nowrap">{{ r.proto }}</td>
          <td class="!py-1 !px-1.5 text-right font-mono">{{ r.acc }}</td>
          <td class="!py-1 !px-1.5 text-right font-mono font-semibold">{{ r.bal }}</td>
          <td class="!py-1 !px-1.5 text-right font-mono font-semibold">{{ r.f1 }}</td>
          <td class="!py-1 !px-1.5 text-right font-mono font-semibold">{{ r.mit }}</td>
          <td class="!py-1 !px-1.5 text-right font-mono">{{ r.mae }}</td>
          <td class="!py-1 !pl-1.5 !pr-0 text-right font-mono">{{ r.auc }}</td>
        </tr>
      </tbody>
    </table>
    <div class="mt-1.5 text-[10px] text-[#5B6C63] flex items-center justify-between gap-2">
      <span>同口径参照：同为 <code>1×</code> 单视角时 M6 为 <b>81.0% / 0.19 格 / 97.2%</b>（高于本地 M4 80.0%）；同为 <code>4×</code> 旋转平均时本地 M4 为 <b>81.0% / 0.19 格 / 97.4%</b>。</span>
      <span class="font-mono shrink-0">outputs/summary.json</span>
    </div>
  </div>
</template>
