# 发布与回滚手册（payments 服务）

## 发布流程

1. 合并到 `main` 后，CI 自动构建镜像，标签为 `release-<日期>-<序号>`，例如 `release-20261208-3`。
2. 先发到 staging：`deployctl release --env staging --tag release-20261208-3`。
3. staging 冒烟测试通过后，在 #deploy 频道发起生产发布申请，写明变更内容和回滚方案。
4. 获批后执行：`deployctl release --env prod --tag release-20261208-3 --canary 10%`，观察 15 分钟再全量。

## 回滚

生产回滚必须先获得批准，审批人见《值班 FAQ》。

回滚到上一个稳定版本：

```
deployctl rollback --env prod --to previous
```

回滚到指定版本：

```
deployctl rollback --env prod --to release-20261207-1
```

回滚后 10 分钟内检查三项指标：支付成功率、P99 延迟、错误日志条数。任何一项没有恢复，就升级为 P1 事故。

## 发布窗口

工作日 10:00–17:00 可以发布；周五 15:00 以后、节假日前一天不发布，紧急修复除外。
