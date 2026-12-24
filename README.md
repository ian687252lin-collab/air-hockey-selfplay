# 桌上曲棍球 AI

從零寫的桌上曲棍球遊戲，加上一個靠**和自己對打**學會打球的 AI。大學課程「人工智慧概論」的期末專案。

**[打開就能玩](https://ian687252lin-collab.github.io/air-hockey-selfplay/)**，手機和電腦都可以，不用安裝。用手機掃這個也行：

<img src="images/qr.png" width="180" alt="遊戲網址的 QR code">

![手機的開始畫面、手機 1 對 1、電腦 4 人混戰](images/screens.png)

## 這是什麼
| 玩法 | 怎麼贏 |
|---|---|
| 1 對 1 | 先進 7 球 |
| 2 對 2 | 先進 7 球，你有一個 AI 隊友 |
| 4 人混戰 | 每人 3 條命、兩顆球同時打，最後留下的贏 |

三種玩法用的是**同一個** AI。它沒有看過人打球，也沒有人教它怎麼打，訓練時只知道自己進球還是失球。

遊戲 AI 常被說「只是反應快」，所以我們先限制它的身體，再看它的判斷值多少：

- **反應**：它看到的永遠是 0.267 秒前的畫面，比 18～24 歲的人「看到就按」的[平均 0.200 秒](https://pmc.ncbi.nlm.nih.gov/articles/PMC4374455)慢。
- **手**：會歪，擊球器的速度和加速度上限跟真人玩家一樣。
- 遊戲裡打開「AI 眼中的你」，就能看到它以為你在的地方。

不能說「它贏得了人類」：要很多真人來打才能證明，我們沒有做。

## 目前的成績
正式考試還沒考，考完會補在這裡。現在網頁上的「高手」是練 40 分鐘的暫時版，先試考過一次：1 對 1 對上我們寫得出最強的規則對手（反應 0.1 秒，會往前試打再出手，AI 訓練時沒看過），每 10 球進 5.9 球（400 場，誤差約 0.15；同樣設定重練一次是 5.6）。

## 怎麼做的
![上排是打球時每 1/15 秒做的事，下排是訓練時多做的事](images/how.png)

- **方法**：深度強化學習的 [PPO](https://arxiv.org/abs/1707.06347)（先打、再檢討、小步修正），加上自我對戰。大約四分之一的對手是過去的自己，才不會學了新招就忘記舊招。
- **看到什麼**：148 個數字，包括自己、其他人和球的位置、速度，還有「沒人碰的話，球接下來 1 秒會去哪裡」。最後這項是程式算好給它的；站哪裡、往哪打、什麼時候打，是它自己學的。
- **做什麼**：每秒決定 15 次，每次從 121 種移動裡選一種。
- **給分**：進一球 +0.25，失一球 −0.25。沒有「靠近球就加分」這類提示。
- **速度**：規則用 [NVIDIA Warp](https://github.com/NVIDIA/warp) 寫，一台筆電（RTX 4060 Laptop）同時打 3072 桌，每秒約 42 萬次決定。
- **網頁版**：規則和神經網路用 JavaScript 重寫了一份，直接在你的手機或電腦上算。自動測試會逐格比對兩份，確定結果一樣。

規則和每個數字的依據（哪些照真實球桌、哪些是我們自己選的）在 [docs/規則和參數依據.md](docs/規則和參數依據.md)。

## 想看程式
| 檔案 | 內容 |
|---|---|
| [src/game.py](src/game.py) | 規則和物理，三種玩法共用一份 |
| [src/view.py](src/view.py) | AI 看到的畫面：先拿舊畫面，再推算到現在 |
| [src/net.py](src/net.py) | 神經網路 |
| [src/train.py](src/train.py) | 自我對戰訓練 |
| [src/rules.py](src/rules.py) | 考試用的規則對手，不拿來訓練 |
| [src/exam6.py](src/exam6.py) | 正式考試 |
| [play/](play) | 網頁版遊戲 |
| [tests/](tests) | 自動測試 |

`src/` 裡其他的程式是分析和小實驗，每支開頭都寫了在量什麼。

## 在自己的電腦上執行
**只想玩**：下載整包後，用瀏覽器打開 `play/index.html`，不用網路。

**想訓練或跑測試**：Windows、Python 3.11、NVIDIA 顯示卡。雙擊 `install.bat` 安裝（約 3 GB），再雙擊 `run_tests.bat` 檢查。練一個 10 分鐘的 AI：

```
.venv\Scripts\python.exe -m src.train --name test --minutes 10 --modes 2,1,1 --worlds 3072 --mb 8192 --lr 0.001 --ent 0.003 --ent_end 0.002 --goal 0.25 --goal_ffa 0.25
```

我們只在一台 Windows 11 筆電上跑過。

## 參考和出處
- 規則：[美國空氣曲棍球協會正式規則](https://goldstandardairhockey.com/usaa-official-rules-of-air-hockey/)；物理數字主要來自[達姆施塔特工業大學的機器人曲棍球論文](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/PuzeLiu/Verena_Thesis_BaselineAgent.pdf)。
- 訓練與評測方法、延遲影子的呈現，參考 chen-006 的 [CR-Kata-v2](https://github.com/chen-006/CR-Kata-v2)、[meow-ai-arena](https://github.com/chen-006/meow-ai-arena) 和 Cichlider 的 [killfield](https://github.com/Cichlider/killfield)。遊戲程式和畫面是另外寫的，沒有用他們的程式或素材。
- 自我對戰、少給提示分數：[Generals.io 的研究](https://arxiv.org/abs/2606.23348)；每場隨機改變身體條件：[Gigaflow](https://arxiv.org/abs/2502.03349)。
- 程式是用 AI 工具 Claude Code 協助寫的。
