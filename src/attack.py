"""逐格看比賽時，判斷誰碰到球、哪一隊正在進攻（1 對 1 和 2 對 2；只給分析程式用，訓練和考試不用）。

一次進攻 = 最後碰球的是這一隊，而且球到了對方半場。球回到自己這邊、換對方攻過來、進球或重新開球就結束。
開局的球剛好在中線上，所以不能用「從負的變正的」判斷，會漏掉每場的第一次進攻。
"""
import torch


class Attack:
    def __init__(self, g):
        self.g, self.n = g, int(g.mode[0]) + 1                # n = 一隊幾個人；座位 0～n-1 是下面那隊
        assert self.n <= 2 and bool((g.mode == g.mode[0]).all()), "只能看 1 對 1 或 2 對 2，而且全部同一種玩法"
        z = lambda k=torch.long: torch.full((len(g.mode),), -1, device=g.bp.device, dtype=k)
        self.who, self.open, self.when = z(), z(), z(torch.int32)     # 最後碰球的座位、進攻中的隊（-1 沒有）、最後碰球的時間

    def step(self):
        """往前一格。之後可以讀：
        live 比賽還沒結束、side 球在哪隊的半場、hit 這一格碰到球、fresh 是新的一碰（連著幾格黏在一起只算一次）、who 誰碰的、
        start 這一格開始進攻的隊（-1 沒有）、goal 被進球的隊（-1 沒有）、won 這一球是不是進攻進的（不是就是自己打進自己的門）、foul 滿 7 秒"""
        g = self.g
        touch, had, fouls = g.touch[:, 0].clone(), g.goals.clone(), g.fouls.clone()
        self.live, now = g.done == 0, g.t.clone()
        g.advance(1)
        in_ = (g.goals - had)[:, [0, 2]] > 0
        self.goal = torch.where(self.live & in_.any(1), in_[:, 1].long(), -1)
        self.won = (self.goal >= 0) & (self.open == 1 - self.goal)
        self.foul = self.live & (g.fouls != fouls)
        self.side = (g.bp[:, 0, 1] > 0).long()
        out = (g.touch[:, 0] < 0) | (self.goal >= 0) | self.foul | (g.done != 0)       # 重新開球：之前的都不算
        self.hit = (g.touch[:, 0] != touch) & self.live & ~out
        near = (g.mp - g.bp[:, :1]).norm(dim=-1).argmin(1)                             # 離球最近的擊球器就是碰球的人
        self.fresh = self.hit & ((near != self.who) | (now - self.when > 3))
        self.when = torch.where(self.hit, now, self.when)
        self.who = torch.where(out, -1, torch.where(self.hit, near, self.who))
        team = torch.where(self.who >= 0, self.who // self.n, -1)
        away = (team >= 0) & (team != self.side)                                       # 最後碰球的隊把球弄到對方半場
        self.start = torch.where(away & (self.open != team), team, -1)
        home = self.open == self.side
        self.open = torch.where(out | (home & ~away), -1, torch.where(away, team, self.open))
        self.team = team
        return self
