<script setup lang="ts">
const rows = [
  {
    id: 'M1',
    name: '实验五同款 3 层 CNN（3 通道染色）',
    params: '219 万参数',
    flow: '66×66 三通道图  →  3 组卷积+池化  →  拉平接巨型全连接层（占 96% 参数）  →  7 类',
    note: '缺点：没有归一化层，巨型全连接层在 955:1 不均下容易死记普通细胞。',
    accent: 'text-[#A8242C]',
    click: 0,
  },
  {
    id: 'M2 / M3',
    name: '残差改进与轻快注意力版（3 通道染色）',
    params: '195–198 万',
    flow: '归一化稳分布  →  4 组残差卷积 + 轻量化注意力门控  →  全局平均池化（去大连接）  →  7 类',
    note: '改法：直连跳线防止加深后学不动，全局平均池化砍掉大连接层；M3 每秒扫近 3,000 个细胞，M5 同结构关掉荧光作旧对照。',
    accent: 'text-[#186A60]',
    click: 1,
  },
  {
    id: 'M4',
    name: '小图改造版 ResNet-18（染色教师）',
    params: '1,117 万参数',
    flow: '借用视觉预训练权重  →  首层 7×7 改 3×3（裁原权重中心）并去首次压缩  →  保 4 倍染色体清晰度',
    note: '定位：不像 AlexNet 把小图硬拉大到 224 既慢又糊；只在训练期充当“带染色参照老师”，上线时不要求染色。',
    accent: 'text-[#3F5F75]',
    click: 1,
  },
  {
    id: 'M6',
    name: '零染色跨模态蒸馏 + 虚拟染色（核心部署版）',
    params: '1,117 万 · 2ch',
    flow: '纯明场+暗场输入  →  改造版 ResNet-18（训练期对齐 M4 特征 + 虚拟荧光解码器）  →  4 视角旋转推理',
    note: '突破：训练时让纯自然光网络跟着 M4 学思路并重建核荧光（r=0.991）；上线彻底撤掉荧光染色，细胞保持存活。',
    accent: 'text-[#1F5A3F]',
    click: 2,
  },
]
</script>

<template>
  <div class="divide-y divide-[#E2E8E4] border-t border-b border-[#D5DFD9]">
    <div
      v-for="r in rows"
      :key="r.id"
      v-click="r.click > 0 ? r.click : false"
      class="py-2.5 transition-opacity duration-300"
      :class="r.id === 'M6' ? 'bg-[#EDF5F0]/75 -mx-2 px-2 rounded' : ''"
    >
      <div class="flex items-baseline justify-between gap-4">
        <div class="flex items-baseline gap-2.5">
          <span class="font-mono text-xs font-bold w-14 shrink-0" :class="r.accent">{{ r.id }}</span>
          <span class="text-[13px] font-semibold text-[#18201B]">{{ r.name }}</span>
        </div>
        <span class="font-mono text-[11px] text-[#64756C] shrink-0">{{ r.params }}</span>
      </div>
      <div class="pl-[66px] mt-1 text-[11.5px] text-[#1F543B] bg-[#F1F6F3] rounded px-2.5 py-1">
        {{ r.flow }}
      </div>
      <p class="pl-[66px] !text-[11.5px] !text-[#4B5A52] !mt-1 !mb-0 leading-snug">
        {{ r.note }}
      </p>
    </div>
  </div>
</template>
