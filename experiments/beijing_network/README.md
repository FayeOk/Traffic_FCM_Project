# 北京路网实验中间文件

此目录归档更大范围北京路网实验中间文件。对 `app/`、`fcm/` 和 `simulation/` 的代码及配置进行引用搜索后，未发现主流程依赖这些文件。

## 文件说明

- `333_backbone.net.xml`、`333_clean.net.xml`：SUMO 路网 XML，含 netconvert 配置注释。前者配置保留主干路、主路等类型并移除若干次级道路；后者配置移除部分非机动车/步行/轨道交通类别及道路类型。
- `333.con.xml`、`333.edg.xml`、`333.nod.xml`、`333.tll.xml`、`333.typ.xml`：对应连接、边、节点、信号灯逻辑和道路类型的 XML 文件名；Netconvert 配置注释将它们列为输入。具体实验用途待补充。
- `beijing_mini.net.xml`：SUMO `<net>` 路网文件，文件中的地理边界约为经度 116.3725–116.3780、纬度 39.9045–39.9085。
- `444.txt`、`555.txt`：路段 ID 列表，每行以 `edge:` 开头；具体用途待补充。

部分 `333.*.xml` 文件中的 NetEdit 配置注释引用 `osm.sumocfg`、`osm.poly.xml.gz`、`osm.passenger.trips.xml` 和 `osm.net.xml.gz` 等外部文件。这些文件不在本目录中，相关配置目前不能独立复现。
