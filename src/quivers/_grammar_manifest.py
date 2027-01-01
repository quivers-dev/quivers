"""Pinned identities for every immutable QVR grammar migration asset.

The manifest makes release aliases explicit and prevents an identity hop from
silently accepting a changed parser snapshot or panproto schema. Updating a
grammar therefore requires updating its migration edge and this manifest in
the same change.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import didactic.api as dx


class GrammarAsset(dx.Model):
    """Content identities of one immutable grammar snapshot.

    Parameters
    ----------
    grammar_json_sha256 : str
        Digest of the grammar JSON.
    node_types_sha256 : str
        Digest of the node-type declarations.
    parser_c_sha256 : str
        Digest of the generated C parser.
    compiled_inputs_sha256 : str
        Digest of the complete parser compilation inputs.
    """

    grammar_json_sha256: str
    node_types_sha256: str
    parser_c_sha256: str
    compiled_inputs_sha256: str


GRAMMAR_ASSETS: dict[str, GrammarAsset] = {
    "v0.2.0": GrammarAsset(
        grammar_json_sha256="a3589f11b2b4b4845f0a8130649607355cd1bd63505c3ba72040666876bbca03",
        node_types_sha256="530eb0dd61b8963c6294ce34265336db6520dc927ad706aceed679b331eb7b57",
        parser_c_sha256="9932756c394deb0a71f3e7718e9894fcc9d9396ccfd5e6771168d65c59d9a02d",
        compiled_inputs_sha256="2b451235635bfe315e0640b37c31291ac6955f6aced6c989436ee038f5ba8d06",
    ),
    "v0.3.0": GrammarAsset(
        grammar_json_sha256="2166403700088b266a46ab2d5fd288dcac16805cf6644f064ac7edd189bd4be2",
        node_types_sha256="17bea32a0e86f484e1400fc2e0861cd974abffe8951a9736de38fe6ea5eb14c7",
        parser_c_sha256="0f0ceec9965c09f3dbf4083869ce9146529a54ccef3428f7dd8a872427e7941e",
        compiled_inputs_sha256="1d46811c1a344bda8f5d502c625554d1ea2a4ead60b666107b43a4f8f75e0b7e",
    ),
    "v0.4.0": GrammarAsset(
        grammar_json_sha256="2f9e6286a72d5526fbd6fcbcc72a620f75b9804ae1060180e039694e24b0bdd6",
        node_types_sha256="360196e3408913c63db36c5f8200ccd98afb9722128949159a486e3c0430e469",
        parser_c_sha256="adba4b436fc4816f46cded9513b2a3609b9b82cda22b773d8027ed19b9539d4c",
        compiled_inputs_sha256="1b04bc7166cfc2e0cbee2ce8fb0cc27be830d411b1ce95f99ef607b41a74a129",
    ),
    "v0.5.0": GrammarAsset(
        grammar_json_sha256="16a2d2ab335edf25160bbeac0fa93f5491139c9ba4fd091ad172769fb62e058f",
        node_types_sha256="ba9e5ca906cacc8e8afdcb534f4f064ee81781b2b3b556c40eea5f50258e6830",
        parser_c_sha256="c6520602f1933b3cb3217fae9b83786d3469d5db3857edbd3e3c5e215bc8b20e",
        compiled_inputs_sha256="0019176286e374d80471c3930d9c1baaa9b00b62467df17afefb006be2289f4e",
    ),
    "v0.6.0": GrammarAsset(
        grammar_json_sha256="e384519a654880e10c32f2eef871597513eafbf911761433f78c31c616516de0",
        node_types_sha256="9ba270b4b303acd22a1d6fb136b42ceb46f23efef3089647357af786d117d02c",
        parser_c_sha256="200813845596dc3185fb3a4977bec130c8cdbb181103e8c247fb1394ddbb1059",
        compiled_inputs_sha256="acf49f3be2399429661c149b679ca690d99b0a2dc94f463dd1f5936e36a53707",
    ),
    "v0.7.0": GrammarAsset(
        grammar_json_sha256="5249be1f1fe6cb2253e712028a2e2013b2c0afc96ccdb94fe225b575e84303f0",
        node_types_sha256="ce638af8faefab881a90428b033eefa3b2bbd766e2d755a00b35c4280451916c",
        parser_c_sha256="d713b001d009386a285c47b94fcae779ab5e16f5370570b7d445c0f952011c47",
        compiled_inputs_sha256="8948662ca1773562d563421cf5574c42c2cd7ed9bc7beef238adfa369181e52b",
    ),
    "v0.9.0": GrammarAsset(
        grammar_json_sha256="fe9188c219012f83fe3d7a1b06d8f2b0e189fbbe56e38ce6df4ae0a156851e01",
        node_types_sha256="48d938e234f479061c3f4e8b5547d3a427018c709276dcb7ccaeeb5d2ff88cac",
        parser_c_sha256="2a2cac1958a8254d62e62605fc35487ac0b6c67560449687adccfb38f6f6176f",
        compiled_inputs_sha256="deccd74d60aa513689f1ea4b47e0dd86ab32719f935685458a0a47bd6d8cf6c1",
    ),
    "v0.11.0": GrammarAsset(
        grammar_json_sha256="7a2b858cbe3171e10faa85d7d48903b750ed3aa391c69de62e0cebe2e4af3068",
        node_types_sha256="9114383417ac38cf861f32f091f8c47826744c556aff9663cdcbedc826fcb6dc",
        parser_c_sha256="7d5e2e81195073ca8bd419e90672e180f68cd8264934ae00da39b8d61c592a3c",
        compiled_inputs_sha256="c1b6e9465e442a9fc0452351dc3008c69e7f858dcdba1ebdbfdb271710f0869a",
    ),
    "v0.14.0": GrammarAsset(
        grammar_json_sha256="029b1612017ce9214d46433e7fe6247adc31cd031a74bae546cb2f1b0770be9d",
        node_types_sha256="e47c2b2530a48a09e6266216d022c115abfe9300240b387ace75067fedfa1fa9",
        parser_c_sha256="014799053caecabba63dcd1603ccf160b065717b5019c5aca279c83fd8ae7b3d",
        compiled_inputs_sha256="efa947844bd465fe5ea53ea235e98a3cc07e68a86c82a94ca63ac568de854acd",
    ),
    "v0.15.0": GrammarAsset(
        grammar_json_sha256="f76a0d8c71f1d3a13c15c61b8594e6c679624f67d2e6534e1ba70d4c55f07260",
        node_types_sha256="47cb59716ba6abb5ab1d621e8a949854b6f61b2da676a60de2b594efb3f6dd9f",
        parser_c_sha256="814b5b2dc75fbd7ade46fa02e5772299f51ecfa76a9cfc3e93cc0efc68771eba",
        compiled_inputs_sha256="ffae70e999fecc8ed33058ac2d680bc6d71c8bf7888bd8db0a33404693f4386b",
    ),
    "v0.19.0": GrammarAsset(
        grammar_json_sha256="7a2463bb21935f683d7f977ec23ac91f5b84eda13826cc95c4e90bb76a32afa9",
        node_types_sha256="62f396e779b6ff7b19a51d17a20ce71886580defbdf5be87cd7c77b9bd831f84",
        parser_c_sha256="48aaab9589adb57c8c1c517adfa4eeb206ac2192b795e92825ea36209d412e20",
        compiled_inputs_sha256="7c273ca205f8e27dc55ce5167f2f3e2ece947753fef9a52a7b02257eb23733bc",
    ),
    "v0.62.0": GrammarAsset(
        grammar_json_sha256="cd7b2f1015bd9c4acbd0c943de6a2b255449fc0dfde686a60c02393349b78dd7",
        node_types_sha256="a3372ef2c0ba3c5aada4a70bb833723d038b6a31f2a52e425e0f55e9d7fff55f",
        parser_c_sha256="22c4deecb689048a9cb510b89c0af708da4f03d326d4f2bd7843856a70b3bef2",
        compiled_inputs_sha256="8f3a10111b43a4740361b664edccbcbd0fee30915e48d7c13586d7513f07300e",
    ),
    "v0.65.0": GrammarAsset(
        grammar_json_sha256="9a19a26cc766da90642bfb3e3dc9e53c53cd720ace37e4970bb21d45f6614bca",
        node_types_sha256="504b213fdeb1c30694248c97dd63bfac32cba1672db26cce628e5e08d111d9e7",
        parser_c_sha256="a6f38c0344319c281c8489af01fa1629902c9a226164d3f47827f66fcec2eb61",
        compiled_inputs_sha256="fb1606d565a947dd5621b708dc866f83af0e6aaf02fa02c5b3e130c3676841ee",
    ),
    "v0.68.0": GrammarAsset(
        grammar_json_sha256="ccec1e1a8156219a78081583a236abba6a2cf588b6d598a7d503c4c3541ed0ed",
        node_types_sha256="1f9f7b6416bcb9665d0d69585ea03031918a399bff326d11b880cda8b9ca1daa",
        parser_c_sha256="4905b4d5d894f60de4aaf36cd502d5c6b9d838727c73433fd44bd35f2288bdb2",
        compiled_inputs_sha256="c1e3462a17daa3fc623b4175d47a171bcd1998a9c8edcf3d01924135bdb618db",
    ),
    "weighted-total-long": GrammarAsset(
        grammar_json_sha256="83865adc49ecb2344e64c9174b43c650315e2a93e13dcb45fb96f6a30c9423fc",
        node_types_sha256="cf013863a2819ecaac82490cc470b3c0296303996d5bfa49bf50760b1ceccfb7",
        parser_c_sha256="6b37a850979cc29fac8a604ea80fd4aad525766cdf2c55be6a014c49cda90b9b",
        compiled_inputs_sha256="725026111802e041223ee5af58dee6d678482b0188113be19404ce7589167f96",
    ),
    "legacy-score-heads": GrammarAsset(
        grammar_json_sha256="91888a7b5ab6ad6c62eb63c61511a10a573d2c0d09bfb9b1595eb92f64f17343",
        node_types_sha256="e1e6ca6dfd762800539fb7e053b36c76ae8dccbef4467e0a9a7ffb440c8610c9",
        parser_c_sha256="7ec052549b35f16a51adb49f150494c429e061f68a235e4cd85e6b8df556e50d",
        compiled_inputs_sha256="87f74775e734456fd0a8f11fa10fdadc3e93836db3b3b9829fd5df723d59d880",
    ),
    "v0.71.0": GrammarAsset(
        grammar_json_sha256="ca19c35692b6bc0c985dccafb6e7ce487dd1bdf4644125d1f2ca3a52ae109263",
        node_types_sha256="fa5dc36d9b5da1392c99c538cebd7d56b9675728e146500fe2dc758f92a4c52e",
        parser_c_sha256="6309ee9d6a2cbc053abec9a3252189fef0642b32041ad9e8f241583ca4fc0038",
        compiled_inputs_sha256="f775fbac1a768db2f46982630037af24fa39517b3e52fe9bb42d54d1cdd6a23e",
    ),
    "named-law-values": GrammarAsset(
        grammar_json_sha256="4ab3bcccb807e675b6ffcf91feee5a9ad63a60ad90f3d035d648fc81e177bcfa",
        node_types_sha256="852aa8dfc55cb36285dd9f0b1ec3f0a8cfd2ccf11722c17e92341a5f488a5d01",
        parser_c_sha256="530d60ef3453bdc7611ad433ce6b36fccd7b4c92bc98e9a59c92bb26c36c6fb6",
        compiled_inputs_sha256="4d20e42c58fb84cce1c14e8e883917058441554f2995100f38b8511d7d9d5718",
    ),
    "explicit-model-bindings": GrammarAsset(
        grammar_json_sha256="3b42464b385d042dc0d3090fc9fb791790f7d8df4831b0140cd558f516a3296b",
        node_types_sha256="c47b3f807df80c68f24b3986f909c872d771b951543ccf3ccdc435a09ed000cb",
        parser_c_sha256="cd68187477621c39b62ffe2f29b5bfda6916d676382dd28a367ccfbbb78c5327",
        compiled_inputs_sha256="6c0138554b845e006b4550aee399ef5ffb6297c62d76cabafbdd97a11265c3aa",
    ),
    "v0.72.0": GrammarAsset(
        grammar_json_sha256="9fc1d8aab9552634c1d47cb9bd0be38bd9768e84f1c2f6df9678c9717fa71f6c",
        node_types_sha256="16d68189c340e863e85798710dab7a895d982ffdccf68c78df08031eef048598",
        parser_c_sha256="d3dfae2748349405d6e25362baeeb8d3f14929e6c082f3157b635bb6e0517c8f",
        compiled_inputs_sha256="cbccba8c72bb77ca3d4a341b77953e1dfc24fa6c84ded3964ccbff2ed8ef7a22",
    ),
    "v0.73.0": GrammarAsset(
        grammar_json_sha256="5619f30a70861659d90f607f5a939ec922f60ecc2d6a2d67dd5b4783e935d3be",
        node_types_sha256="2396aee8fb9880baf83f511e2fb8c0294280641ee45edca160bee8cdc8597e65",
        parser_c_sha256="93f8d4c4812bbf4457675ceba9d170b868065cb14185bb4a46c775a05d4a169e",
        compiled_inputs_sha256="d30b8c4a62ef77ba6269c603018a50bc12980fd222905bc4102655f5f5a500e7",
    ),
    "v0.75.0": GrammarAsset(
        grammar_json_sha256="08c2adb6936baeccd6ba048171052b7b653195867882521e533c476d504f463a",
        node_types_sha256="b4f2e51ce22af83d7ee8681b1353bb204db3f4e4ccd55b8f57a302d2d19aa36b",
        parser_c_sha256="2d0bc697a75f483db898c4816ca4e316971179e3aebfeb97ec8ede00e1f25f77",
        compiled_inputs_sha256="53a183194ef2887d7fa42fa500aa2e4762a86da5cbd0d6eed7978b978acda1dd",
    ),
    "v0.76.0": GrammarAsset(
        grammar_json_sha256="599b4c160b1eb9656ed37ffdb6ae48144106bf19ba1692ae23d6c53ba84a55db",
        node_types_sha256="2417c284ad517a6f30e754cdfeb2500bb6c57ff17a25c2068f2a41f50d941a09",
        parser_c_sha256="e18518a584b9d316ef99bd2dd81064ca8e5acdfafc1e14921beb738fb8edb37d",
        compiled_inputs_sha256="750f106e14f039d1e2b12b3bc726a78a9969aede0712b2a498a51b818b38dfc6",
    ),
    "v0.77.0": GrammarAsset(
        grammar_json_sha256="f7c90835c63127da9a842102b0411d3a72838d3de12e5638fb3109412fa6ae55",
        node_types_sha256="9b331901490fab1dabc31f8e452537721aa1ab460aca2c35f0b2d3268df375e1",
        parser_c_sha256="41eb20f34d1f8b87632a0bbcc0d0d49b45b1b203f49950103dce769dbf096aa6",
        compiled_inputs_sha256="e2578d364d8ba609ea1ae954905f1a7fbda63449963e7f725fadba1a2ba013d0",
    ),
    "v0.78.0": GrammarAsset(
        grammar_json_sha256="5e4b872718285ac899d6aea2e0729d33caa4b3cfc4169eb6c621b678532752af",
        node_types_sha256="952e9ff26ffbcabe20e334bba9d7266aece57882c770e9a82f90a56472ccef7f",
        parser_c_sha256="11ab7e66fbc718df6f989473d097511fdc4920daeeab03f55bebc69e7e1c171f",
        compiled_inputs_sha256="09805f5bead1a3c6871f1985d85d8d7a31fe58ddf6d87e80a9293fae9465c340",
    ),
    "v0.84.0": GrammarAsset(
        grammar_json_sha256="8e19ed08cef35bcd13285ff6718a1f0b359f8ef42a5b8f87f6c6aae9e30ec4f9",
        node_types_sha256="023f626ab2421428b5177d65c6fd56ff9c21ec04fbec4ce57776135ede076e54",
        parser_c_sha256="3bb984eee9222f30abfb235c817accb5921e649b7b7a9b66e20c4aea4245706c",
        compiled_inputs_sha256="3f66c2bde623e644c8c928d0dc073353e78c07270f8d5039e1fe265e0dc67b41",
    ),
    "v0.86.0": GrammarAsset(
        grammar_json_sha256="d130f7204dda031017cb2d66028509c25698e9c198eaf7568480db9e6852860b",
        node_types_sha256="706a37113dfeee23dbcea35d050bc0db8d63a887db5889c0f198a7316131ec26",
        parser_c_sha256="99a3bdd7008dd3cdf1a403dbaf23c9a8a792ada594dc5edb7acba4c64d0a5840",
        compiled_inputs_sha256="0799562439fbcecf70e3614b524e24ecff2a15269f89c28b783a47653bef1599",
    ),
    "v0.90.0": GrammarAsset(
        grammar_json_sha256="20a2f4323b9db9b0f7b2dce90dabc9f2f8e4a78517749a5f2a0daad3cb0f9ab0",
        node_types_sha256="469d56ba250cec72bfb22727bde019581428b4797a353917278beb3da2c4fc6d",
        parser_c_sha256="36923421d0057cd2d4fbac25bac3b300acb112bf08f7d18974786732a51297b2",
        compiled_inputs_sha256="b53f8cee0e2706399a2a6f77a8c802b3c898f62fad055d24d1050e73d9c842f7",
    ),
    "v0.97.0": GrammarAsset(
        grammar_json_sha256="70bb3799a5e3fb8da25fe058c812d834c43baea09a5e9beb840211e19dcfc34c",
        node_types_sha256="28a9978af3ee6e96bdf0ccaa383456510e7fa853f870926ac62ebfef9d1faba8",
        parser_c_sha256="03f59be63ae15ac76cf5c8a8fc46a32eaf7071f38840095110c78849f7be8f01",
        compiled_inputs_sha256="237c7c27f7a16c923e8185e854c3029e95e7be57acd013253820c4b899779580",
    ),
    "v0.98.0": GrammarAsset(
        grammar_json_sha256="246c784d3b884a716e3bd0228ec3a56adf77beb392588d1728f6cf5ff94db4b2",
        node_types_sha256="05623974253abe11d45a35be98dd3bda08de24dcb9e6aae7d42e78e6df062376",
        parser_c_sha256="a17f82b79d800db33160f38605609919fc6d158897db4b97f87ecc02f119b9aa",
        compiled_inputs_sha256="39e668003844a98600f96e0d91fcf702badeedf962fdf90aae523f17721b72e0",
    ),
    "v0.99.0": GrammarAsset(
        grammar_json_sha256="623ce095da380db4799bf37d863b1c7f2180b1b09f63ff048b8c01f5ef322991",
        node_types_sha256="94a2b360aeda6686eece3b94f64e8c61e292ab1d30c1780d080b17f5c5362470",
        parser_c_sha256="78ae7cb0ed71da629162f8133221db4d0c3a81672ec73204321b118e019128f9",
        compiled_inputs_sha256="c3a4e7fdf2db316005803f3f35ec19e532c4cf924acc32416769e4c03f7eb8ba",
    ),
    "HEAD": GrammarAsset(
        grammar_json_sha256="623ce095da380db4799bf37d863b1c7f2180b1b09f63ff048b8c01f5ef322991",
        node_types_sha256="94a2b360aeda6686eece3b94f64e8c61e292ab1d30c1780d080b17f5c5362470",
        parser_c_sha256="78ae7cb0ed71da629162f8133221db4d0c3a81672ec73204321b118e019128f9",
        compiled_inputs_sha256="c3a4e7fdf2db316005803f3f35ec19e532c4cf924acc32416769e4c03f7eb8ba",
    ),
}


REVISION_SNAPSHOTS: dict[str, str] = {
    "v0.2.0": "v0.2.0",
    "v0.3.0": "v0.3.0",
    "v0.4.0": "v0.4.0",
    "v0.5.0": "v0.5.0",
    "v0.6.0": "v0.6.0",
    "v0.7.0": "v0.7.0",
    "v0.9.0": "v0.9.0",
    "v0.10.0": "v0.9.0",
    "v0.11.0": "v0.11.0",
    "v0.14.0": "v0.14.0",
    "v0.15.0": "v0.15.0",
    "v0.16.0": "v0.15.0",
    "v0.17.0": "v0.15.0",
    "v0.18.0": "v0.15.0",
    "v0.19.0": "v0.19.0",
    "v0.62.0": "v0.62.0",
    "v0.64.2": "v0.62.0",
    "v0.65.0": "v0.65.0",
    "v0.66.0": "v0.65.0",
    "v0.67.0": "v0.65.0",
    "v0.68.0": "v0.68.0",
    "v0.69.0": "v0.68.0",
    "v0.70.0": "v0.68.0",
    "weighted-total-long": "weighted-total-long",
    "legacy-score-heads": "legacy-score-heads",
    "v0.71.0": "v0.71.0",
    "named-law-values": "named-law-values",
    "explicit-model-bindings": "explicit-model-bindings",
    "v0.72.0": "v0.72.0",
    "v0.73.0": "v0.73.0",
    "v0.74.0": "v0.73.0",
    "v0.75.0": "v0.75.0",
    "v0.76.0": "v0.76.0",
    "v0.77.0": "v0.77.0",
    "v0.78.0": "v0.78.0",
    "v0.79.0": "v0.78.0",
    "v0.80.0": "v0.78.0",
    "v0.81.0": "v0.78.0",
    "v0.82.0": "v0.78.0",
    "v0.83.0": "v0.78.0",
    "v0.84.0": "v0.84.0",
    "v0.85.0": "v0.84.0",
    "v0.86.0": "v0.86.0",
    "v0.87.0": "v0.86.0",
    "v0.88.0": "v0.86.0",
    "v0.89.0": "v0.86.0",
    "v0.90.0": "v0.90.0",
    "v0.91.0": "v0.90.0",
    "v0.92.0": "v0.90.0",
    "v0.93.0": "v0.90.0",
    "v0.94.0": "v0.90.0",
    "v0.95.0": "v0.90.0",
    "v0.96.0": "v0.90.0",
    "v0.97.0": "v0.97.0",
    "v0.98.0": "v0.98.0",
    "v0.99.0": "v0.99.0",
    "v0.100.0": "v0.99.0",
    "HEAD": "HEAD",
}


SCHEMA_COMMITS: dict[str, str] = {
    "v0.2.0": "6f196541a2ab2aa2da5c7b15092b830223182c560906c4e8cc6bb48ef2ed800b",
    "v0.3.0": "2a07e8c196d5940d1c28f214483226d5a81f0c786e33762c2589d83aecdf0e7c",
    "v0.4.0": "64d16c54715f2e17c3a2fee3e99937385a0d2725223c386bcdd3fab0928e5f86",
    "v0.5.0": "eee9a69337072ce17cd87d7f55a13f7a1962bc9ef481d420ea645629421891e7",
    "v0.6.0": "e7f3c52f5f620e257916f3309b491f2ba28bdc99f61e65c01fc09160fccb56fc",
    "v0.7.0": "4dc96fd3f603a33beccd12ebe98714255aa5054c17b6eb6d82359dc3d217e2eb",
    "v0.9.0": "3634493012b19a7d633cd83077c6641b04038b486da27a3c9994de74bbf2d41b",
    "v0.10.0": "3634493012b19a7d633cd83077c6641b04038b486da27a3c9994de74bbf2d41b",
    "v0.11.0": "ab721b802bdefea5151d1f1ff79df38c582f29d71e9eef66bd73e362c8ad12ab",
    "v0.14.0": "0987657b46c47c394d23f2d24ba4c75046e70538dbb7583a99c3dabdf0f803de",
    "v0.15.0": "56fde386d73bc4667726dc29f4a17ceeae070ed2a3effd10695a69c41c0a3079",
    "v0.16.0": "56fde386d73bc4667726dc29f4a17ceeae070ed2a3effd10695a69c41c0a3079",
    "v0.17.0": "56fde386d73bc4667726dc29f4a17ceeae070ed2a3effd10695a69c41c0a3079",
    "v0.18.0": "56fde386d73bc4667726dc29f4a17ceeae070ed2a3effd10695a69c41c0a3079",
    "v0.19.0": "b4b20dd709fb0466384f12e5c9fbfaf959013a426bbb82ba0806a8d75ac2877e",
    "v0.62.0": "2378d1a97cf516892cb9b4484300fb9cb91e40fc5a91b9131821c9dac43c65f4",
    "v0.64.2": "2378d1a97cf516892cb9b4484300fb9cb91e40fc5a91b9131821c9dac43c65f4",
    "v0.65.0": "aeb1e4fe23a32aecb550bbd7216c6a43ee5396b63ecda4e3ba06f9d6a2a0440f",
    "v0.66.0": "aeb1e4fe23a32aecb550bbd7216c6a43ee5396b63ecda4e3ba06f9d6a2a0440f",
    "v0.67.0": "aeb1e4fe23a32aecb550bbd7216c6a43ee5396b63ecda4e3ba06f9d6a2a0440f",
    "v0.68.0": "62c2f93f6ab9c544c79bf4960acaeb1b5b5c17371f62992c2936873e797a2ed9",
    "v0.69.0": "62c2f93f6ab9c544c79bf4960acaeb1b5b5c17371f62992c2936873e797a2ed9",
    "v0.70.0": "62c2f93f6ab9c544c79bf4960acaeb1b5b5c17371f62992c2936873e797a2ed9",
    "weighted-total-long": "d28058f4a7626aa094633fe3003cb712c6eb978c875daeaffdeba64a03db251f",
    "legacy-score-heads": "81b701e58a6f6fe131de2d7a92a4251b5a33da9615b40a093a7eda1dce91fc17",
    "v0.71.0": "3bdfb7ddf38d1ebec2b533e51540b873952589156e10ba7f2a442cadbb71f250",
    "named-law-values": "ac1198dc8d9e76c5e9615fcbc35d0aa62cc31f29e08c7308099b6439418e457f",
    "explicit-model-bindings": "c9fa87497f27f0fb862561602731a2c68def76d643616c5777d247354fe0aeb5",
    "v0.72.0": "cc279318096d3438f001eac32796de7ee48f84dda8ca088ebe5119dcc0a26dc4",
    "v0.73.0": "5ddedc11e69e44da697f01cbdb490597fc0fdb0bd58343322489fbd8d50f002d",
    "v0.74.0": "5ddedc11e69e44da697f01cbdb490597fc0fdb0bd58343322489fbd8d50f002d",
    "v0.75.0": "a98a1ce1ce32cf7abdddf9eda7f36b78f57466004fb09f35c2c3a8352fa9545f",
    "v0.76.0": "2cb265f076ee645f4e739f29d315e8cd85f52405a6d6bea533ff61ea1383c7d2",
    "v0.77.0": "91a0e3fa64139f3b908cbb501be48e97af48d930f48787f7525131d48b33ccf2",
    "v0.78.0": "5850b5dcc5c5ea8ac2f9ab72275968bf2c97649c8ad13d921ae3d65d5134a8d3",
    "v0.79.0": "5850b5dcc5c5ea8ac2f9ab72275968bf2c97649c8ad13d921ae3d65d5134a8d3",
    "v0.80.0": "5850b5dcc5c5ea8ac2f9ab72275968bf2c97649c8ad13d921ae3d65d5134a8d3",
    "v0.81.0": "5850b5dcc5c5ea8ac2f9ab72275968bf2c97649c8ad13d921ae3d65d5134a8d3",
    "v0.82.0": "5850b5dcc5c5ea8ac2f9ab72275968bf2c97649c8ad13d921ae3d65d5134a8d3",
    "v0.83.0": "5850b5dcc5c5ea8ac2f9ab72275968bf2c97649c8ad13d921ae3d65d5134a8d3",
    "v0.84.0": "5850b5dcc5c5ea8ac2f9ab72275968bf2c97649c8ad13d921ae3d65d5134a8d3",
    "v0.85.0": "5850b5dcc5c5ea8ac2f9ab72275968bf2c97649c8ad13d921ae3d65d5134a8d3",
    "v0.86.0": "41c5832ce8c1d41314d28895c9f01b577ea060f0e71d3ca41e2a07977bdaa4df",
    "v0.87.0": "41c5832ce8c1d41314d28895c9f01b577ea060f0e71d3ca41e2a07977bdaa4df",
    "v0.88.0": "41c5832ce8c1d41314d28895c9f01b577ea060f0e71d3ca41e2a07977bdaa4df",
    "v0.89.0": "41c5832ce8c1d41314d28895c9f01b577ea060f0e71d3ca41e2a07977bdaa4df",
    "v0.90.0": "1a0e8ec5192372e429a84989b8ae0eaba33b87075b8edea4f045e80177bb715c",
    "v0.91.0": "1a0e8ec5192372e429a84989b8ae0eaba33b87075b8edea4f045e80177bb715c",
    "v0.92.0": "1a0e8ec5192372e429a84989b8ae0eaba33b87075b8edea4f045e80177bb715c",
    "v0.93.0": "1a0e8ec5192372e429a84989b8ae0eaba33b87075b8edea4f045e80177bb715c",
    "v0.94.0": "1a0e8ec5192372e429a84989b8ae0eaba33b87075b8edea4f045e80177bb715c",
    "v0.95.0": "1a0e8ec5192372e429a84989b8ae0eaba33b87075b8edea4f045e80177bb715c",
    "v0.96.0": "1a0e8ec5192372e429a84989b8ae0eaba33b87075b8edea4f045e80177bb715c",
    "v0.97.0": "81425656d4559a6e31c4a7c2d62064b101988e0f810a693cc6eddc206a3f2971",
    "v0.98.0": "4720c3bd037f782fa910420cc9d3dab44ea66cef9b8db5f552ff5bed7c124e8a",
    "v0.99.0": "cb52f2010b7f8b01c6542dc0f45ce11616931bca98ebd604341e90dc20a35bef",
    "v0.100.0": "cb52f2010b7f8b01c6542dc0f45ce11616931bca98ebd604341e90dc20a35bef",
    "HEAD": "cb52f2010b7f8b01c6542dc0f45ce11616931bca98ebd604341e90dc20a35bef",
}


def snapshot_for(revision: str) -> str:
    try:
        return REVISION_SNAPSHOTS[revision]
    except KeyError as error:
        raise ValueError(
            f"revision {revision!r} is absent from the grammar manifest"
        ) from error


def revisions_are_identical(source_revision: str, target_revision: str) -> bool:
    """Whether the manifest asserts one grammar and schema identity."""
    source_snapshot = snapshot_for(source_revision)
    target_snapshot = snapshot_for(target_revision)
    return (
        GRAMMAR_ASSETS[source_snapshot] == GRAMMAR_ASSETS[target_snapshot]
        and SCHEMA_COMMITS[source_revision] == SCHEMA_COMMITS[target_revision]
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compiled_inputs_sha256(src_dir: Path) -> str:
    """Hash every source/header byte that contributes to the shared library."""
    paths = [src_dir / "parser.c"]
    scanner = src_dir / "scanner.c"
    if scanner.is_file():
        paths.append(scanner)
    paths.extend(sorted((src_dir / "tree_sitter").rglob("*.h")))
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(src_dir).as_posix()):
        relative = path.relative_to(src_dir).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def verify_snapshot(snapshot: str, src_dir: Path) -> None:
    """Reject a parser source tree whose pinned files have drifted."""
    try:
        expected = GRAMMAR_ASSETS[snapshot]
    except KeyError as error:
        raise ValueError(
            f"snapshot {snapshot!r} is absent from the grammar manifest"
        ) from error
    actual = GrammarAsset(
        grammar_json_sha256=_sha256(src_dir / "grammar.json"),
        node_types_sha256=_sha256(src_dir / "node-types.json"),
        parser_c_sha256=_sha256(src_dir / "parser.c"),
        compiled_inputs_sha256=compiled_inputs_sha256(src_dir),
    )
    if actual != expected:
        raise ValueError(
            f"immutable parser snapshot {snapshot!r} does not match its hash manifest: "
            f"expected {expected!r}, got {actual!r}"
        )


__all__ = [
    "GRAMMAR_ASSETS",
    "REVISION_SNAPSHOTS",
    "SCHEMA_COMMITS",
    "GrammarAsset",
    "compiled_inputs_sha256",
    "revisions_are_identical",
    "snapshot_for",
    "verify_snapshot",
]
