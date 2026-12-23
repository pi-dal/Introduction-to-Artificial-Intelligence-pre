<script setup lang="ts">
import ActionIconButton from '@antfu/design/components/Action/ActionIconButton.vue'
import DisplayBadge from '@antfu/design/components/Display/DisplayBadge.vue'
import DisplayNumber from '@antfu/design/components/Display/DisplayNumber.vue'
import FeedbackLoading from '@antfu/design/components/Feedback/FeedbackLoading.vue'
import FeedbackTip from '@antfu/design/components/Feedback/FeedbackTip.vue'
import LayoutTabs from '@antfu/design/components/Layout/LayoutTabs.vue'
import LayoutToolbar from '@antfu/design/components/Layout/LayoutToolbar.vue'
import { provideColorScheme } from '@antfu/design/composables/colorScheme'
import { useDark, useToggle } from '@vueuse/core'
import { computed, onMounted, shallowRef } from 'vue'
import BenchmarkView from './components/BenchmarkView.vue'
import CytometerView from './components/CytometerView.vue'
import InspectView from './components/InspectView.vue'
import TrainView from './components/TrainView.vue'
import type { MetaPayload, SampleItem } from './types'

const isDark = useDark()
const toggleDark = useToggle(isDark)
provideColorScheme(() => (isDark.value ? 'dark' : 'light'))

const activeTab = shallowRef('inspect')
const meta = shallowRef<MetaPayload | null>(null)
const samples = shallowRef<SampleItem[]>([])
const loadError = shallowRef('')

const navTabs = computed(() => [
  { value: 'inspect', label: '单细胞显微诊断', icon: 'i-ph:microscope-duotone' },
  { value: 'cytometer', label: '虚拟流式细胞仪', icon: 'i-ph:chart-bar-duotone' },
  { value: 'train', label: '模型控训状态机', icon: 'i-ph:sliders-horizontal-duotone' },
  {
    value: 'benchmark',
    label: '多架构评测与流形',
    icon: 'i-ph:dna-duotone',
    count: meta.value?.summary_table?.length ?? 5,
  },
])

async function fetchBootstrap() {
  try {
    const [mRes, sRes] = await Promise.all([
      fetch('/api/meta'),
      fetch('/api/samples'),
    ])
    if (!mRes.ok || !sRes.ok)
      throw new Error('后端 API 未就绪，请先启动 server.py')
    meta.value = await mRes.json()
    const sJson = await sRes.json()
    samples.value = sJson.samples ?? []
  }
  catch (e) {
    loadError.value = e instanceof Error ? e.message : String(e)
  }
}

onMounted(() => {
  fetchBootstrap()
})
</script>

<template>
  <div class="min-h-screen bg-base color-base flex flex-col">
    <!-- Top Sticky Glass Toolbar -->
    <LayoutToolbar sticky glass>
      <template #start>
        <div class="flex gap-2.5 items-center">
          <div class="rounded-lg bg-active border border-active h-8 w-8 flex items-center justify-center">
            <span class="i-ph:plant-duotone color-active text-lg" />
          </div>
          <div class="flex flex-col leading-tight">
            <span class="text-sm font-medium color-base">
              BBBC048 活细胞周期显微工作台
            </span>
            <span class="text-micro color-muted font-mono">
              Label-Free Mitotic Cycle · Imaging Flow Cytometry
            </span>
          </div>
        </div>
      </template>

      <template #end>
        <div class="flex gap-2 items-center">
          <span v-if="meta" class="hidden md:inline-flex gap-1.5 items-center text-xs color-muted font-mono">
            <DisplayNumber :value="meta.total_cells" suffix="cells" />
          </span>
          <DisplayBadge
            v-if="meta"
            :text="`Device: ${meta.device}`"
            color="emerald"
            icon="i-ph:cpu-duotone"
          />
          <ActionIconButton
            :icon="isDark ? 'i-ph:sun-duotone' : 'i-ph:moon-duotone'"
            :tooltip="isDark ? '切换日间显微模式' : '切换荧光暗室模式'"
            @click="toggleDark()"
          />
        </div>
      </template>
    </LayoutToolbar>

    <!-- Primary Navigation Bar -->
    <div class="px-5 pt-2 bg-secondary/60 border-b border-base">
      <div class="mx-auto max-w-[1400px]">
        <LayoutTabs v-model="activeTab" :tabs="navTabs" variant="underline" />
      </div>
    </div>

    <!-- Main Workbench Surface -->
    <main class="mx-auto px-5 py-5 max-w-[1400px] w-full flex-1">
      <FeedbackTip v-if="loadError" type="error" icon="i-ph:warning-circle-duotone" class="mb-4">
        {{ loadError }}
      </FeedbackTip>

      <div v-if="!meta && !loadError" class="py-24 flex items-center justify-center">
        <FeedbackLoading />
      </div>

      <template v-else-if="meta">
        <InspectView
          v-show="activeTab === 'inspect'"
          :phases="meta.phases"
          :checkpoints="meta.checkpoints"
          :samples="samples"
          @go-train="activeTab = 'train'"
        />
        <CytometerView
          v-if="activeTab === 'cytometer'"
          :checkpoints="meta.checkpoints"
        />
        <TrainView
          v-if="activeTab === 'train'"
          @checkpoints-updated="fetchBootstrap"
        />
        <BenchmarkView
          v-if="activeTab === 'benchmark'"
          :summary-table="meta.summary_table"
          :figures="meta.figures"
          :test-count="meta.split.test"
        />
      </template>
    </main>
  </div>
</template>
