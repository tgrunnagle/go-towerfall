// The name of the next bot: "Bot 1", or "Bot N" with the lowest N that no bot in the list has
export const nextBotName = (bots) => {
  const taken = new Set(bots.map(bot => bot.playerName));
  let number = 1;
  while (taken.has(`Bot ${number}`)) number++;
  return `Bot ${number}`;
};
