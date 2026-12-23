<script setup lang="ts">
import ActionButton from '@antfu/design/components/Action/ActionButton.vue'
import DisplayBadge from '@antfu/design/components/Display/DisplayBadge.vue'
import DisplayDuration from '@antfu/design/components/Display/DisplayDuration.vue'
import DisplayKeyValue from '@antfu/design/components/Display/DisplayKeyValue.vue'
import DisplayNumber from '@antfu/design/components/Display/DisplayNumber.vue'
import DisplayProportionBar from '@antfu/design/components/Display/DisplayProportionBar.vue'
import FeedbackEmptyState from '@antfu/design/components/Feedback/FeedbackEmptyState.vue'
import FeedbackTip from '@antfu/design/components/Feedback/FeedbackTip.vue'
import FormField from '@antfu/design/components/Form/FormField.vue'
import FormNumberInput from '@antfu/design/components/Form/FormNumberInput.vue'
import FormSelect from '@antfu/design/components/Form/FormSelect.vue'
import LayoutDataTable from '@antfu/design/components/Layout/LayoutDataTable.vue'
import { computed, onMounted, shallowRef, useTemplateRef, watch } from 'vue'
import type { BatchResult, CheckpointInfo } from '../types'

const props = defineProps<{
  checkpoints: CheckpointInfo[]
}>()

const batchInput = useTemplateRef<HTMLInputElement>('batchInput')
const selectedCkpt = shallowRef('')
const sampleCount = shallowRef(300)
const uploadedFiles = shallowRef<File[]>([])
const isRunning = shallowRef(false)
const errorMsg = shallowRef('')
const result = shallowRef<BatchResult | null>(null)

const ckptOptions = computed(() =>
  props.checkpoints.map(c => ({
    value: c.id,
    label: `${c.exp} (${c.modality === 'label_free' ? '2ch 无标记' : '3ch 全通道'})`,
  })),
)

const proportionSegments = computed(() => {
  if (!result.value)
    return []
  return result.value.distribution
    .filter(d => d.count > 0)
    .map(d => ({ label: `${d.name} (${d.pct}%)`, value: d.count, color: d.color }))
})

const maxPct = computed(() => {
  if (!result.value)
    return 50
  return Math.max(...result.value.distribution.map(d => d.pct), 10)
})

const columns = [
  { key: 'cell_id', label: '细胞 ID', sortable: true },
  { key: 'true_phase', label: '真实周期', sortable: true },
  { key: 'pred_phase', label: '预测周期', sortable: true },
  { key: 'confidence', label: '置信度', align: 'right' as const, sortable: true },
  { key: 'match', label: '核验状态', align: 'center' as const },
]

watch(
  () => props.checkpoints,
  (list) => {
    if (!selectedCkpt.value && list.length > 0)
      selectedCkpt.value = list[0].id
  },
  { immediate: true },
)

async function runCytometry() {
  if (!selectedCkpt.value)
    return
  isRunning.value = true
  errorMsg.value = ''
  try {
    const fd = new FormData()
    fd.append('ckpt', selectedCkpt.value)
    fd.append('sample_count', String(sampleCount.value))
    for (const f of uploadedFiles.value)
      fd.append('files', f)

    const res = await fetch('/api/batch', { method: 'POST', body: fd })
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }))
      throw new Error(err.detail || '虚拟流式分析失败')
    }
    result.value = await res.json()
  }
  catch (e) {
    errorMsg.value = e instanceof Error ? e.message : String(e)
  }
  finally {
    isRunning.value = false
  }
}

function onFilesPicked(ev: Event) {
  const input = ev.target as HTMLInputElement
  uploadedFiles.value = Array.from(input.files ?? [])
}

function clearUploaded() {
  uploadedFiles.value = []
  if (batchInput.value)
    batchInput.value.value = ''
}

onMounted(() => {
  if (selectedCkpt.value)
    runCytometry()
})
</script>

<template>
  <div class="grid gap-5 lg:grid-cols-[310px_1fr] items-start">
    <!-- Left Control Panel -->
    <aside class="p-4 bio-surface flex flex-col gap-4">
      <h2 class="text-sm font-medium color-base flex gap-2 items-center">
        <span class="i-ph:chart-bar-duotone color-active text-base" />
        虚拟流式细胞仪配置
      </h2>

      <FormField label="选择推理模型">
        <FormSelect v-model="selectedCkpt" :options="ckptOptions" class="w-full" />
      </FormField>

      <FormField label="随机抽检测试集细胞数" description="未上传本地图像时从 4,840 测试细胞随机采样">
        <FormNumberInput v-model="sampleCount" :min="50" :max="1000" :step="50" />
      </FormField>

      <FormField label="批量上传细胞图像 (可选)">
        <div class="flex flex-col gap-2">
          <ActionButton
            variant="action"
            icon="i-ph:folder-open-duotone"
            class="w-full justify-center"
            @click="batchInput?.click()"
          >
            {{ uploadedFiles.length ? `已选 ${uploadedFiles.length} 张图像` : '选择多张显微图像' }}
          </ActionButton>
          <ActionButton
            v-if="uploadedFiles.length"
            size="sm"
            variant="text"
            @click="clearUploaded"
          >
            清空已选并切回测试集抽检
          </ActionButton>
          <input
            ref="batchInput"
            type="file"
            multiple
            accept="image/*"
            class="hidden"
            @change="onFilesPicked"
          >
        </div>
      </FormField>

      <ActionButton
        variant="primary"
        icon="i-ph:play-circle-duotone"
        :loading="isRunning"
        class="w-full justify-center py-2"
        @click="runCytometry"
      >
        运行群落周期统计
      </ActionButton>

      <ActionButton
        v-if="result"
        variant="action"
        icon="i-ph:download-simple-duotone"
        :href="result.csv_url"
        class="w-full justify-center"
      >
        导出完整 CSV 实验记录
      </ActionButton>
    </aside>

    <!-- Right Population Analytics -->
    <section class="flex flex-col gap-4">
      <FeedbackTip v-if="errorMsg" type="error" icon="i-ph:warning-circle-duotone">
        {{ errorMsg }}
      </FeedbackTip>

      <template v-if="result">
        <!-- Key Biological Indices -->
        <div class="p-4 bio-surface grid grid-cols-2 sm:grid-cols-4 gap-4">
          <DisplayKeyValue label="增殖指数 PI (S+G2+M)" orientation="stacked">
            <span class="color-active">
              <DisplayNumber :value="result.proliferation_index" suffix="%" :options="{ maximumFractionDigits: 2 }" />
            </span>
          </DisplayKeyValue>
          <DisplayKeyValue label="有丝分裂指数 MI (M 期)" orientation="stacked">
            <DisplayNumber :value="result.mitotic_index" suffix="%" :options="{ maximumFractionDigits: 2 }" />
          </DisplayKeyValue>
          <DisplayKeyValue label="实时处理通量" orientation="stacked">
            <DisplayNumber :value="result.throughput" suffix="cells/s" :options="{ maximumFractionDigits: 0 }" />
          </DisplayKeyValue>
          <DisplayKeyValue label="批量分析耗时" orientation="stacked">
            <DisplayDuration :ms="result.elapsed_ms" colorize />
          </DisplayKeyValue>
        </div>

        <!-- 7-Phase Distribution Chart + Proportion Bar -->
        <div class="p-4 bio-surface flex flex-col gap-4">
          <div class="flex flex-wrap gap-2 items-center justify-between">
            <h3 class="text-sm font-medium color-base">
              细胞群落周期分布 (N = {{ result.total }})
            </h3>
            <div class="text-xs color-muted flex gap-2 items-center">
              <DisplayBadge :text="`间期 ${result.interphase_count}`" color="teal" />
              <DisplayBadge :text="`分裂期 ${result.mitotic_count}`" color="amber" />
            </div>
          </div>

          <DisplayProportionBar :segments="proportionSegments" :height="10" />

          <div class="grid grid-cols-7 gap-2.5 pt-2 items-end h-44">
            <div
              v-for="d in result.distribution"
              :key="d.name"
              class="flex flex-col gap-1.5 h-full items-center justify-end"
            >
              <span class="text-micro font-mono color-muted tabular-nums">
                {{ d.count }} ({{ d.pct.toFixed(1) }}%)
              </span>
              <div class="w-full flex-1 flex items-end bg-sunken rounded-md overflow-hidden p-0.5">
                <div
                  class="w-full rounded transition-all duration-300"
                  :style="{
                    height: `${Math.max((d.pct / maxPct) * 100, d.count > 0 ? 5 : 0)}%`,
                    backgroundColor: d.color,
                  }"
                />
              </div>
              <span class="text-xs font-mono color-base truncate max-w-full">
                {{ d.name.slice(0, 4) }}
              </span>
            </div>
          </div>
        </div>

        <!-- Cell-Level Table -->
        <div class="bio-surface overflow-hidden">
          <div class="px-4 py-2.5 border-b border-base flex items-center justify-between">
            <span class="text-xs font-medium color-base">细胞逐条判读明细 (前 40 条)</span>
            <span class="text-micro font-mono color-faint">支持点击列头排序</span>
          </div>
          <div class="max-h-72 overflow-y-auto">
            <LayoutDataTable
              :columns="columns"
              :rows="result.records"
              :row-key="(r, idx) => `${r.cell_id}-${idx}`"
            >
              <template #cell="{ column, value }">
                <template v-if="column.key === 'confidence'">
                  <DisplayNumber :value="Number(value) * 100" suffix="%" :options="{ maximumFractionDigits: 1 }" />
                </template>
                <template v-else-if="column.key === 'pred_phase'">
                  <DisplayBadge :text="String(value)" />
                </template>
                <template v-else-if="column.key === 'match'">
                  <DisplayBadge
                    v-if="value === true"
                    text="一致"
                    color="emerald"
                  />
                  <DisplayBadge
                    v-else-if="value === false"
                    text="边界差异"
                    color="amber"
                  />
                  <span v-else class="color-faint">-</span>
                </template>
                <template v-else>
                  <span class="font-mono text-xs">{{ value }}</span>
                </template>
              </template>
            </LayoutDataTable>
          </div>
        </div>
      </template>

      <FeedbackEmptyState
        v-else
        icon="i-ph:chart-bar-duotone"
        title="等待运行虚拟流式细胞统计"
        description="选择模型与抽检样本数后，即可输出群体增殖指数 PI、有丝分裂指数 MI 与细胞级明细 CSV。"
      />
    </section>
  </div>
</template>
