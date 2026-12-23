<script setup lang="ts">
const stages = [
  { label: 'G1 生长', short: 'G1', color: '#2B7A9E' },
  { label: 'S 复制', short: 'S', color: '#1B998B' },
  { label: 'G2 准备', short: 'G2', color: '#52A97A' },
  { label: '前期', short: '前', color: '#E8924C' },
  { label: '中期', short: '中', color: '#DC6B4A' },
  { label: '后期', short: '后', color: '#C82834' },
  { label: '末期', short: '末', color: '#7B3FA0' },
]

const CX = 155
const CY = 148
const R = 88

const pts = stages.map((s, i) => {
  const rad = (-90 + (360 / stages.length) * i) * (Math.PI / 180)
  return {
    ...s,
    x: CX + R * Math.cos(rad),
    y: CY + R * Math.sin(rad),
    lx: CX + (R + 30) * Math.cos(rad),
    ly: CY + (R + 30) * Math.sin(rad),
  }
})

const g2 = pts[2]
const pro = pts[3]
const meta = pts[4]
const g1 = pts[0]
</script>

<template>
  <div class="h-full flex flex-col justify-between">
    <svg viewBox="0 0 310 296" class="w-full max-w-[295px] mx-auto block select-none">
      <circle :cx="CX" :cy="CY" :r="R" fill="none" stroke="#D2DFD7" stroke-width="1.8" />

      <path
        :d="`M ${g2.x} ${g2.y} Q ${CX + 96} ${CY + 64} ${pro.x} ${pro.y}`"
        fill="none"
        stroke="#256B4B"
        stroke-width="3"
        stroke-linecap="round"
      />

      <path
        :d="`M ${meta.x} ${meta.y} Q ${CX - 82} ${CY - 12} ${g1.x} ${g1.y}`"
        fill="none"
        stroke="#C82834"
        stroke-width="2.4"
        stroke-dasharray="5 4"
        stroke-linecap="round"
      />

      <circle :cx="CX" :cy="CY" r="44" fill="#FAFBF9" stroke="#DFE8E3" stroke-width="1" stroke-dasharray="3 4" />

      <text
        :x="CX"
        :y="CY - 5"
        text-anchor="middle"
        fill="#18201B"
        style="font-size: 12px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;"
      >
        环形步数
      </text>
      <text
        :x="CX"
        :y="CY + 13"
        text-anchor="middle"
        fill="#56655D"
        style="font-size: 10px; font-weight: 400; font-family: 'DM Sans', 'PingFang SC', sans-serif;"
      >
        差越远罚越重
      </text>

      <g v-for="p in pts" :key="p.short">
        <circle :cx="p.x" :cy="p.y" r="11" :fill="p.color" fill-opacity="0.14" />
        <circle :cx="p.x" :cy="p.y" r="6.5" :fill="p.color" stroke="#FAFBF9" stroke-width="2" />
        <text
          :x="p.lx"
          :y="p.ly + 4"
          text-anchor="middle"
          fill="#1B2620"
          style="font-size: 11px; font-weight: 500; font-family: 'DM Sans', 'PingFang SC', sans-serif;"
        >
          {{ p.label }}
        </text>
      </g>
    </svg>

    <div class="flex items-center justify-center gap-5 text-[11px] pt-2 border-t border-[#E4EAE6] text-[#3B4B42]">
      <span class="flex items-center gap-1.5">
        <span class="h-2 w-2 rounded-full bg-[#256B4B]" />
        差 1 格（G2 → 前期）：轻罚
      </span>
      <span class="flex items-center gap-1.5">
        <span class="h-2 w-2 rounded-full bg-[#C82834]" />
        跨半圈（中期 → G1）：平方重罚
      </span>
    </div>
  </div>
</template>
