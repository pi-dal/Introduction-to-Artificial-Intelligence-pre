<script setup lang="ts">
import DisplayBadge from '@antfu/design/components/Display/DisplayBadge.vue'
import DisplayNumber from '@antfu/design/components/Display/DisplayNumber.vue'
import LayoutDataTable from '@antfu/design/components/Layout/LayoutDataTable.vue'
import OverlayModal from '@antfu/design/components/Overlay/OverlayModal.vue'
import { computed, shallowRef } from 'vue'
import type { FigureInfo } from '../types'

const props = defineProps<{
  summaryTable: Record<string, any>[]
  figures: FigureInfo[]
  testCount?: number
}>()

const activeFigId = shallowRef(props.figures[0]?.id ?? 'fig8_virtual_staining.png')
const zoomOpen = shallowRef(false)

const activeFigure = computed(() =>
  props.figures.find(f => f.id === activeFigId.value) ?? props.figures[0] ?? null,
)

const columns = [
  { key: '实验模型', label: '实验模型', sortable: true },
  { key: '推理口径', label: '推理口径', sortable: true },
  { key: '准确率 (Acc)', label: 'Acc', align: 'right' as const, sortable: true },
  { key: '平衡准确率 (BalAcc)', label: 'BalAcc', align: 'right' as const, sortable: true },
  { key: '宏平均 F1', label: 'Macro-F1', align: 'right' as const, sortable: true },
  { key: '有丝分裂4期召回', label: '分裂期召回', align: 'right' as const, sortable: true },
  { key: '闭环步数误差', label: '闭环误差', align: 'right' as const, sortable: true },
  { key: 'Macro-AUC', label: 'Macro-AUC', align: 'right' as const, sortable: true },
  { key: '参数量 (M)', label: '参数 (M)', align: 'right' as const, sortable: true },
  { key: '推理通量 (cells/s)', label: '通量 /s', align: 'right' as const, sortable: true },
]
</script>

<template>
  <div class="flex flex-col gap-5">
    <!-- 5-Model Quantitative Table -->
    <div class="bio-surface overflow-hidden">
      <div class="px-4 py-3 border-b border-base flex flex-wrap gap-2 items-center justify-between">
        <h2 class="text-sm font-medium color-base flex gap-2 items-center">
          <span class="i-ph:table-duotone color-active text-base" />
          控制变量 CNN 测试集实测对比 (Test Set N = {{ (testCount ?? 4840).toLocaleString() }})
        </h2>
        <div class="flex gap-2">
          <DisplayBadge text="零染色部署: M6_LabelFree_KD (2ch)" color="emerald" />
          <DisplayBadge text="染色对照: M4_ResNet18 (3ch)" color="amber" />
        </div>
      </div>

      <LayoutDataTable
        :columns="columns"
        :rows="summaryTable"
        :row-key="(row) => String(row['实验模型'])"
      >
        <template #cell="{ column, value }">
          <template v-if="column.key === '实验模型'">
            <div class="flex gap-2 items-center">
              <span class="font-mono text-xs font-medium color-base">{{ value }}</span>
              <DisplayBadge
                v-if="String(value).includes('M6_LabelFree_KD')"
                text="2ch 最优"
                color="emerald"
              />
              <DisplayBadge
                v-else-if="String(value).includes('M4')"
                text="3ch 教师"
                color="teal"
              />
              <DisplayBadge
                v-else-if="String(value).includes('LabelFree')"
                text="2ch"
                color="amber"
              />
            </div>
          </template>
          <template v-else-if="column.key === '推理口径'">
            <DisplayBadge :text="String(value || '1x 单视角')" :color="false" />
          </template>
          <template v-else-if="column.key === '推理通量 (cells/s)'">
            <DisplayNumber :value="Number(value)" :options="{ maximumFractionDigits: 0 }" />
          </template>
          <template v-else-if="column.key === '参数量 (M)'">
            <DisplayNumber :value="Number(value)" suffix="M" :options="{ minimumFractionDigits: 2, maximumFractionDigits: 2 }" />
          </template>
          <template v-else>
            <DisplayNumber :value="Number(value)" :options="{ minimumFractionDigits: 4, maximumFractionDigits: 4 }" />
          </template>
        </template>
      </LayoutDataTable>
    </div>

    <!-- Interactive Scientific Atlas Viewer -->
    <div class="p-4 bio-surface flex flex-col gap-4">
      <div class="flex flex-wrap gap-2 items-center justify-between">
        <h3 class="text-sm font-medium color-base flex gap-2 items-center">
          <span class="i-ph:images-duotone color-active text-base" />
          实验评估图谱与无监督细胞周期流形
        </h3>
        <span class="text-xs color-muted">点击图像可全屏放大检视</span>
      </div>

      <div class="flex flex-wrap gap-1.5">
        <button
          v-for="fig in figures"
          :key="fig.id"
          type="button"
          class="px-2.5 py-1 text-xs border rounded-md transition flex gap-1.5 items-center cursor-pointer"
          :class="activeFigure?.id === fig.id
            ? 'border-active bg-active color-active font-medium'
            : 'border-base bg-sunken color-muted hover:bg-hover hover:color-base'"
          @click="activeFigId = fig.id"
        >
          <span>{{ fig.tag }}</span>
          <span class="op50">·</span>
          <span>{{ fig.title }}</span>
        </button>
      </div>

      <div
        v-if="activeFigure"
        class="p-3 bio-well cursor-zoom-in flex flex-col gap-2 items-center"
        @click="zoomOpen = true"
      >
        <img
          :src="`/api/figures/${activeFigure.id}`"
          :alt="activeFigure.title"
          class="rounded-md max-h-[520px] w-auto object-contain bg-white"
        >
        <span class="text-xs color-muted">{{ activeFigure.title }}</span>
      </div>
    </div>

    <OverlayModal
      v-if="activeFigure"
      v-model:open="zoomOpen"
      :title="activeFigure.title"
      description="BBBC048 实测高分辨率科学图谱"
    >
      <img
        :src="`/api/figures/${activeFigure.id}`"
        :alt="activeFigure.title"
        class="rounded-md max-h-[78vh] w-full object-contain bg-white"
      >
    </OverlayModal>
  </div>
</template>
