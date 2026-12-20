import * as Haptics from 'expo-haptics';

import { getSettings } from '@/state/settings';

const when = (act: () => Promise<void>) => () => {
  if (getSettings().haptics) act().catch(() => undefined);
};

export const feel = {
  pick: when(() => Haptics.selectionAsync()),
  play: when(() => Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Light)),
  made: when(() => Haptics.notificationAsync(Haptics.NotificationFeedbackType.Success)),
  missed: when(() => Haptics.notificationAsync(Haptics.NotificationFeedbackType.Warning)),
};
