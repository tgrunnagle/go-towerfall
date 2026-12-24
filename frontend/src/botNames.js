// The mark that the Bot Service appends to the name of a bot added by difficulty, as " (H)"
const DIFFICULTY_MARK = / \([EMH]\)$/;

// The name of the next bot, without a mark: "Bot 1", or "Bot N" with the lowest N that no bot in
// the list has, with a mark or without
export const nextBotName = (bots) => {
  const taken = new Set(bots.map(bot => bot.playerName.replace(DIFFICULTY_MARK, '')));
  let number = 1;
  while (taken.has(`Bot ${number}`)) number++;
  return `Bot ${number}`;
};
