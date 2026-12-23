<script setup lang="ts">
const phases = [
  { name: 'G1 生长', pct: '44.4%', color: '#2B7A9E' },
  { name: 'S 复制', pct: '26.7%', color: '#1B998B' },
  { name: 'G2 准备', pct: '26.7%', color: '#52A97A' },
  { name: '前期', pct: '1.88%', color: '#E8924C' },
  { name: '中期', pct: '0.21%', color: '#DC6B4A' },
  { name: '后期', pct: '0.05%', color: '#C82834' },
  { name: '末期', pct: '0.08%', color: '#7B3FA0' },
]

const CX = 180
const CY = 175
const R = 102

const nodes = phases.map((p, i) => {
  const rad = (-90 + (360 / phases.length) * i) * (Math.PI / 180)
  return {
    ...p,
    x: CX + R * Math.cos(rad),
    y: CY + R * Math.sin(rad),
    lx: CX + (R + 38) * Math.cos(rad),
    ly: CY + (R + 38) * Math.sin(rad),
  }
})
</script>

<template>
  <svg viewBox="0 0 360 350" class="w-full max-w-[330px] mx-auto select-none block">
    <circle :cx="CX" :cy="CY" :r="R" fill="none" stroke="#D2DFD7" stroke-width="1.8" />
    <circle :cx="CX" :cy="CY" r="68" fill="none" stroke="#E4ECE7" stroke-width="1" stroke-dasharray="3 5" />

    <g class="bio-slide-orbit">
      <circle
        :cx="CX"
        :cy="CY"
        :r="R"
        fill="none"
        stroke="#256B4B"
        stroke-width="2.4"
        stroke-dasharray="38 640"
        stroke-linecap="round"
      />
    </g>

    <text
      :x="CX"
      :y="CY - 10"
      text-anchor="middle"
      fill="#18201B"
      style="font-size: 21px; font-weight: 600; font-family: 'JetBrains Mono', Menlo, monospace;"
    >
      32,266
    </text>
    <text
      :x="CX"
      :y="CY + 11"
      text-anchor="middle"
      fill="#256B4B"
      style="font-size: 11.5px; font-weight: 500; font-family: 'DM Sans', 'PingFang SC', sans-serif;"
    >
      个活细胞 · 7 期循环
    </text>
    <text
      :x="CX"
      :y="CY + 28"
      text-anchor="middle"
      fill="#66776E"
      style="font-size: 10px; font-weight: 400; font-family: 'DM Sans', 'PingFang SC', sans-serif;"
    >
      最稀有后期仅 15 张
    </text>

    <g v-for="node in nodes" :key="node.name">
      <circle :cx="node.x" :cy="node.y" r="12.5" :fill="node.color" fill-opacity="0.13" />
      <circle :cx="node.x" :cy="node.y" r="7" :fill="node.color" stroke="#FAFBF9" stroke-width="2" />
      <text
        :x="node.lx"
        :y="node.ly - 1"
        text-anchor="middle"
        fill="#18201B"
        style="font-size: 11.5px; font-weight: 600; font-family: 'DM Sans', 'PingFang SC', sans-serif;"
      >
        {{ node.name }}
      </text>
      <text
        :x="node.lx"
        :y="node.ly + 12"
        text-anchor="middle"
        fill="#66776E"
        style="font-size: 9.5px; font-weight: 400; font-family: 'JetBrains Mono', Menlo, monospace;"
      >
        {{ node.pct }}
      </text>
    </g>
  </svg>
</template>
