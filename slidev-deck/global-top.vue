<script setup lang="ts">
import { useNav } from '@slidev/client'
import { computed } from 'vue'

const { currentPage, total } = useNav()
const progressPct = computed(() => `${Math.round((currentPage.value / Math.max(total.value, 1)) * 100)}%`)
</script>

<template>
  <footer
    v-if="currentPage > 1"
    class="pointer-events-none fixed bottom-0 left-0 right-0 px-11 pb-2.5 flex items-center justify-between text-[10.5px] font-mono text-[#6F7E76] z-10"
  >
    <span>BBBC048 活细胞周期识别 · 李冠烨 许辰楠 邢艺瀚</span>
    <div class="flex items-center gap-2.5">
      <div class="w-16 h-[2px] bg-[#E2E8E4] overflow-hidden">
        <div class="h-full bg-[#256B4B] transition-all duration-300" :style="{ width: progressPct }" />
      </div>
      <span class="tabular-nums">{{ String(currentPage).padStart(2, '0') }} / {{ String(total).padStart(2, '0') }}</span>
    </div>
  </footer>
</template>
